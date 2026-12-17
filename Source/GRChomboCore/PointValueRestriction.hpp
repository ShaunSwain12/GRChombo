/* GRChombo
 * Copyright 2012 The GRChombo collaboration.
 * Please refer to LICENSE in GRChombo's root directory.
 */

#ifndef POINTVALUERESTRICTION_HPP_
#define POINTVALUERESTRICTION_HPP_

#include "Copier.H"
#include "DisjointBoxLayout.H"
#include "FArrayBox.H"
#include "LevelData.H"

#include "UsingNamespace.H"

/// Fine-to-coarse restriction of cell-centred point values
/**
 * GRChombo stores point values at cell centres.  Chombo's CoarseAverage
 * replaces each coarse value by the average of the fine cells it covers,
 * which for point values is a second-order approximation (error
 * +h^2/8 Laplacian(u) at refinement ratio 2, h the fine spacing).
 *
 * This class instead evaluates, in each direction, the centred
 * a_points-point Lagrange interpolant of the fine values at the coarse cell
 * centre (which lies midway between two fine cells), as a tensor product.
 * a_points = 2 reproduces the 2^D-cell average; 4 and 6 give fourth and
 * sixth order.  The stencil reaches a_points/2 - 1 fine cells beyond the
 * coarsened fine box, so the fine ghost cells must be filled (exchange and
 * coarse-fine interpolation) before restrictToCoarse() is called.
 *
 * Use together with point-value coarse-to-fine interpolation of matching
 * order (FourthOrderFillPatch / FourthOrderFineInterp with 5 or 7 points):
 * mixing a high-order operator with the default second-order one is worse
 * than using the default pair, whose leading errors partly cancel.
 */
class PointValueRestriction
{
  public:
    PointValueRestriction();

    /// a_points: 2, 4 or 6 points per direction; a_ref_ratio must be even.
    void define(const DisjointBoxLayout &a_fine_grids, int a_num_comps,
                int a_ref_ratio, int a_points);

    bool isDefined() const { return m_defined; }

    int points() const { return m_points; }

    /// Number of fine ghost cells that must be valid in a_fine.
    int fineGhostsNeeded() const { return m_points / 2 - 1; }

    /// Overwrite a_coarse, where it is covered by the fine level, with the
    /// restriction of a_fine (components a_comps of both).
    void restrictToCoarse(LevelData<FArrayBox> &a_coarse,
                          const LevelData<FArrayBox> &a_fine,
                          const Interval &a_comps);

    /// All components.
    void restrictToCoarse(LevelData<FArrayBox> &a_coarse,
                          const LevelData<FArrayBox> &a_fine)
    {
        restrictToCoarse(a_coarse, a_fine, a_fine.interval());
    }

  protected:
    /// Restrict one patch, components [a_comp0, a_comp0 + a_num_comps).
    void restrictPatch(FArrayBox &a_coarse, const FArrayBox &a_fine,
                       const Box &a_coarse_box, int a_comp0,
                       int a_num_comps) const;

    bool m_defined;
    int m_points;
    int m_ref_ratio;
    int m_num_comps;
    std::vector<double> m_weights; //!< m_points Lagrange weights at the centre
    DisjointBoxLayout m_coarsened_fine_grids;
    LevelData<FArrayBox> m_coarsened_fine_data;

    // copier to the coarse level, rebuilt only when the coarse layout changes
    Copier m_copier;
    DisjointBoxLayout m_copier_coarse_grids;
    IntVect m_copier_coarse_ghosts;
    bool m_copier_defined;
};

#endif /* POINTVALUERESTRICTION_HPP_ */
