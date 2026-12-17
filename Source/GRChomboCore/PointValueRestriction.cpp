/* GRChombo
 * Copyright 2012 The GRChombo collaboration.
 * Please refer to LICENSE in GRChombo's root directory.
 */

#include "PointValueRestriction.hpp"
#include "MayDay.H"
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

PointValueRestriction::PointValueRestriction()
    : m_defined(false), m_points(0), m_ref_ratio(0), m_num_comps(0),
      m_copier_defined(false)
{
}

void PointValueRestriction::define(const DisjointBoxLayout &a_fine_grids,
                                   int a_num_comps, int a_ref_ratio,
                                   int a_points)
{
    CH_TIME("PointValueRestriction::define");
    if (a_points != 2 && a_points != 4 && a_points != 6)
        MayDay::Error("PointValueRestriction: points must be 2, 4 or 6");
    if (a_ref_ratio < 2 || a_ref_ratio % 2 != 0)
        MayDay::Error("PointValueRestriction: refinement ratio must be even");

    m_points = a_points;
    m_ref_ratio = a_ref_ratio;
    m_num_comps = a_num_comps;

    // Fine cell q of the block 0..r-1 under a coarse cell sits at
    // x_q = (q + 1/2)/r - 1/2 coarse spacings from the coarse centre.
    // Centred stencil: q = r/2 - n/2, ..., r/2 + n/2 - 1.
    const int n = m_points;
    const int r = m_ref_ratio;
    m_weights.assign(n, 0.);
    for (int k = 0; k < n; ++k)
    {
        const double xk = (r / 2 - n / 2 + k + 0.5) / r - 0.5;
        double wk = 1.;
        for (int l = 0; l < n; ++l)
        {
            if (l == k)
                continue;
            const double xl = (r / 2 - n / 2 + l + 0.5) / r - 0.5;
            wk *= (0. - xl) / (xk - xl);
        }
        m_weights[k] = wk;
    }

    m_coarsened_fine_grids = DisjointBoxLayout();
    coarsen(m_coarsened_fine_grids, a_fine_grids, m_ref_ratio);
    m_coarsened_fine_data.define(m_coarsened_fine_grids, m_num_comps,
                                 IntVect::Zero);
    m_copier_defined = false;
    m_defined = true;
}

void PointValueRestriction::restrictPatch(FArrayBox &a_coarse,
                                          const FArrayBox &a_fine,
                                          const Box &a_coarse_box, int a_comp0,
                                          int a_num_comps) const
{
    const int n = m_points;
    const int r = m_ref_ratio;
    const int offset = r / 2 - n / 2; // first fine sample relative to r*I

    // extents: coarse cells nc[d], fine samples nf[d] starting at flo[d]
    int nc[SpaceDim], nf[SpaceDim], flo[SpaceDim];
    for (int d = 0; d < SpaceDim; ++d)
    {
        nc[d] = a_coarse_box.size(d);
        flo[d] = r * a_coarse_box.smallEnd(d) + offset;
        nf[d] = r * (nc[d] - 1) + n;
    }
    {
        IntVect lo, hi;
        for (int d = 0; d < SpaceDim; ++d)
        {
            lo[d] = flo[d];
            hi[d] = flo[d] + nf[d] - 1;
        }
        if (!a_fine.box().contains(Box(lo, hi)))
            MayDay::Error("PointValueRestriction: fine data do not cover the "
                          "stencil (too few fine ghost cells)");
    }

    // strides
    const Box &fbox = a_fine.box();
    long fstride[SpaceDim];
    {
        long stride = 1;
        for (int d = 0; d < SpaceDim; ++d)
        {
            fstride[d] = stride;
            stride *= fbox.size(d);
        }
    }
    const Box &cbox = a_coarse.box();
    long cstride[SpaceDim];
    {
        long stride = 1;
        for (int d = 0; d < SpaceDim; ++d)
        {
            cstride[d] = stride;
            stride *= cbox.size(d);
        }
    }

    // after pass p, directions < p are coarse and >= p fine
    long size[SpaceDim + 1];
    for (int p = 0; p <= SpaceDim; ++p)
    {
        long sz = 1;
        for (int d = 0; d < SpaceDim; ++d)
            sz *= (d < p) ? nc[d] : nf[d];
        size[p] = sz;
    }
    std::vector<double> buf_a(size[1]);
    long max_size = 1;
    for (int p = 2; p <= SpaceDim; ++p)
        max_size = std::max(max_size, size[p]);
    std::vector<double> buf_b(max_size), buf_c(max_size);
    const double *const w = m_weights.data();

    for (int icomp = 0; icomp < a_num_comps; ++icomp)
    {
        const double *const fine = a_fine.dataPtr(a_comp0 + icomp);
        // pass 0: direction 0, reading the fine fab
        {
            const long outer = size[1] / nc[0];
            for (long o = 0; o < outer; ++o)
            {
                long rem = o;
                long row_off = 0;
                for (int d = 1; d < SpaceDim; ++d)
                {
                    const long id = rem % nf[d];
                    rem /= nf[d];
                    row_off += (flo[d] + id - fbox.smallEnd(d)) * fstride[d];
                }
                const double *const row =
                    fine + row_off + (flo[0] - fbox.smallEnd(0)) * fstride[0];
                double *const out = buf_a.data() + o * nc[0];
                for (int i = 0; i < nc[0]; ++i)
                {
                    const double *const src = row + r * i;
                    double val = 0.;
                    for (int k = 0; k < n; ++k)
                        val += w[k] * src[k];
                    out[i] = val;
                }
            }
        }
        // passes 1..SpaceDim-1: contiguous inner loops over coarse indices
        const double *in = buf_a.data();
        for (int d = 1; d < SpaceDim; ++d)
        {
            double *out_buf = (d % 2 == 1) ? buf_b.data() : buf_c.data();
            long inner = 1;
            for (int e = 0; e < d; ++e)
                inner *= nc[e];
            long outer = 1;
            for (int e = d + 1; e < SpaceDim; ++e)
                outer *= nf[e];
            for (long o = 0; o < outer; ++o)
            {
                const double *const in_o = in + o * inner * nf[d];
                double *const out_o = out_buf + o * inner * nc[d];
                for (int i = 0; i < nc[d]; ++i)
                {
                    double *const out_row = out_o + i * inner;
                    const double *const src0 = in_o + (long)(r * i) * inner;
                    for (long ii = 0; ii < inner; ++ii)
                        out_row[ii] = 0.;
                    for (int k = 0; k < n; ++k)
                    {
                        const double wk = w[k];
                        const double *const src = src0 + k * inner;
#pragma omp simd
                        for (long ii = 0; ii < inner; ++ii)
                            out_row[ii] += wk * src[ii];
                    }
                }
            }
            in = out_buf;
        }
        // copy to the coarse fab
        double *const coarse = a_coarse.dataPtr(a_comp0 + icomp);
        const long row_len = nc[0];
        const long rows = size[SpaceDim] / row_len;
        for (long o = 0; o < rows; ++o)
        {
            long rem = o;
            long off =
                (a_coarse_box.smallEnd(0) - cbox.smallEnd(0)) * cstride[0];
            for (int d = 1; d < SpaceDim; ++d)
            {
                const long id = rem % nc[d];
                rem /= nc[d];
                off += (a_coarse_box.smallEnd(d) + id - cbox.smallEnd(d)) *
                       cstride[d];
            }
            const double *const src = in + o * row_len;
            double *const dst = coarse + off;
            for (long ii = 0; ii < row_len; ++ii)
                dst[ii] = src[ii];
        }
    }
}

void PointValueRestriction::restrictToCoarse(LevelData<FArrayBox> &a_coarse,
                                             const LevelData<FArrayBox> &a_fine,
                                             const Interval &a_comps)
{
    CH_TIME("PointValueRestriction::restrictToCoarse");
    CH_assert(m_defined);
    CH_assert(a_comps.end() < m_num_comps);
    CH_assert(a_fine.nComp() >= m_num_comps);

    // Restrict every local patch, threading over (patch, component chunk)
    // pairs so that ranks with fewer patches than threads use all threads.
    DataIterator dit = m_coarsened_fine_grids.dataIterator();
    const int nbox = dit.size();
    const int ncomp = a_comps.size();
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif
    int nchunk = 1;
    if (nthreads > 1 && nbox > 0)
        nchunk = std::max(
            1, std::min(ncomp, (4 * nthreads + nbox - 1) / std::max(nbox, 1)));
#pragma omp parallel for schedule(dynamic)
    for (int itask = 0; itask < nbox * nchunk; ++itask)
    {
        const int ibox = itask / nchunk;
        const int ichunk = itask % nchunk;
        const int comp0 = a_comps.begin() + (ichunk * ncomp) / nchunk;
        const int comp1 = a_comps.begin() + ((ichunk + 1) * ncomp) / nchunk;
        if (comp1 <= comp0)
            continue;
        const DataIndex dind = dit[ibox];
        restrictPatch(m_coarsened_fine_data[dind], a_fine[dind],
                      m_coarsened_fine_grids[dind], comp0, comp1 - comp0);
    }

    // Copy to the coarse level, into its valid and ghost cells, as
    // CoarseAverage does (via LevelData::copyTo without a Copier).  The
    // Copier is kept until the coarse layout changes.
    if (!m_copier_defined ||
        !(a_coarse.disjointBoxLayout() == m_copier_coarse_grids) ||
        a_coarse.ghostVect() != m_copier_coarse_ghosts)
    {
        CH_TIME("PointValueRestriction::copier");
        m_copier.define(m_coarsened_fine_grids, a_coarse.getBoxes(),
                        a_coarse.ghostVect());
        m_copier_coarse_grids = a_coarse.disjointBoxLayout();
        m_copier_coarse_ghosts = a_coarse.ghostVect();
        m_copier_defined = true;
    }
    m_coarsened_fine_data.copyTo(a_comps, a_coarse, a_comps, m_copier);
}
