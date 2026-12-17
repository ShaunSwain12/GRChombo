/* GRChombo
 * Copyright 2012 The GRChombo collaboration.
 * Please refer to LICENSE in GRChombo's root directory.
 */

#ifndef WEYL4_HPP_
#define WEYL4_HPP_

#include "CCZ4.hpp"
#include "Cell.hpp"
#include "Coordinates.hpp"
#include "EighthOrderDerivatives.hpp"
#include "FourthOrderDerivatives.hpp"
#include "MayDay.H"
#include "SixthOrderDerivatives.hpp"
#include "Tensor.hpp"
#include "TensorAlgebra.hpp"
#include "UserVariables.hpp" //This files needs c_NUM - total number of components
#include "simd.hpp"
#include <array>

//! Struct for the E and B fields
template <class data_t> struct EBFields_t
{
    Tensor<2, data_t> E; //!< Electric component of Weyltensor
    Tensor<2, data_t> B; //!< Magnetic component of Weyltensor
};

//! Struct for the null tetrad
template <class data_t> struct Tetrad_t
{
    Tensor<1, data_t> u; //!< the vector u^i
    Tensor<1, data_t> v; //!< the vector v^i
    Tensor<1, data_t> w; //!< the vector w^i
};

//! Struct for the Newman Penrose scalar
template <class data_t> struct NPScalar_t
{
    data_t Real; // Real component
    data_t Im;   // Imaginary component
};

//!  Calculates the Weyl4 scalar for spacetimes without matter content
/*!
   This class calculates the Weyl4 scalar real and im parts using definitions
   from Alcubierres book "Introduction to 3+1 Numerical Relativity". We use a
   decomposition of the Weyl tensor in electric and magnetic parts, which then
   is used together with the tetrads defined in "gr-qc/0104063" to calculate the
   Weyl4 scalar.
*/
class Weyl4
{
  public:
    // Use the variable definitions containing the needed quantities
    template <class data_t> using Vars = CCZ4Vars::VarsWithGauge<data_t>;
    template <class data_t>
    using Diff2Vars = ADMConformalVars::Diff2VarsNoGauge<data_t>;

    //! Constructor of class Weyl4
    /*!
        Takes in the centre for the calculation of the tetrads, grid spacing,
        the formulation and the order of the finite differences (4, 6 or 8;
        use the order of the evolution).
    */
    Weyl4(const std::array<double, CH_SPACEDIM> a_center, const double a_dx,
          const int a_formulation = CCZ4RHS<>::USE_CCZ4,
          const int a_deriv_order = 4)
        : m_center(a_center), m_dx(a_dx), m_deriv(a_dx), m_deriv6(a_dx),
          m_deriv8(a_dx), m_deriv_order(a_deriv_order),
          m_formulation(a_formulation)
    {
        if (m_deriv_order != 4 && m_deriv_order != 6 && m_deriv_order != 8)
        {
            MayDay::Error("Weyl4: the derivative order must be 4, 6 or 8");
        }
    }

    //! The compute member which calculates the wave quantities at each point on
    //! the grid
    template <class data_t> void compute(Cell<data_t> current_cell) const;

  protected:
    const std::array<double, CH_SPACEDIM> m_center; //!< The grid center
    const double m_dx;                              //!< the grid spacing
    const FourthOrderDerivatives m_deriv;  //!< for calculating derivs of vars
    const SixthOrderDerivatives m_deriv6;  //!< used if m_deriv_order == 6
    const EighthOrderDerivatives m_deriv8; //!< used if m_deriv_order == 8
    const int m_deriv_order;               //!< order of the derivatives
    const int m_formulation;               //!< CCZ4 or BSSN?

    //! First derivatives of the variables in vars_t, of order m_deriv_order
    template <template <typename> class vars_t, class data_t>
    auto weyl_diff1(const Cell<data_t> &current_cell) const
    {
        if (m_deriv_order == 8)
            return m_deriv8.template diff1<vars_t>(current_cell);
        else if (m_deriv_order == 6)
            return m_deriv6.template diff1<vars_t>(current_cell);
        return m_deriv.template diff1<vars_t>(current_cell);
    }

    //! Second derivatives of the variables in vars_t, of order m_deriv_order
    template <template <typename> class vars_t, class data_t>
    auto weyl_diff2(const Cell<data_t> &current_cell) const
    {
        if (m_deriv_order == 8)
            return m_deriv8.template diff2<vars_t>(current_cell);
        else if (m_deriv_order == 6)
            return m_deriv6.template diff2<vars_t>(current_cell);
        return m_deriv.template diff2<vars_t>(current_cell);
    }

    //! Advection terms of the variables in vars_t, of order m_deriv_order
    template <template <typename> class vars_t, class data_t>
    auto weyl_advection(const Cell<data_t> &current_cell,
                        const Tensor<1, data_t> &shift) const
    {
        if (m_deriv_order == 8)
            return m_deriv8.template advection<vars_t>(current_cell, shift);
        else if (m_deriv_order == 6)
            return m_deriv6.template advection<vars_t>(current_cell, shift);
        return m_deriv.template advection<vars_t>(current_cell, shift);
    }

    //! Compute spatial volume element
    template <class data_t>
    Tensor<3, data_t> compute_epsilon3_LUU(const Vars<data_t> &vars,
                                           const Tensor<2, data_t> &h_UU) const;

    //! Calculation of Weyl_4 scalar
    template <class data_t>
    NPScalar_t<data_t> compute_Weyl4(const EBFields_t<data_t> &ebfields,
                                     const Vars<data_t> &vars,
                                     const Vars<Tensor<1, data_t>> &d1,
                                     const Diff2Vars<Tensor<2, data_t>> &d2,
                                     const Tensor<2, data_t> &h_UU,
                                     const Coordinates<data_t> &coords) const;

    //! Calculation of the tetrads
    template <class data_t>
    Tetrad_t<data_t>
    compute_null_tetrad(const Vars<data_t> &vars, const Tensor<2, data_t> &h_UU,
                        const Coordinates<data_t> &coords) const;

    //! Calulation of the decomposition of the Weyl tensor in Electric and
    //! Magnetic fields
    template <class data_t>
    EBFields_t<data_t> compute_EB_fields(const Vars<data_t> &vars,
                                         const Vars<Tensor<1, data_t>> &d1,
                                         const Diff2Vars<Tensor<2, data_t>> &d2,
                                         const Tensor<3, data_t> &epsilon3_LUU,
                                         const Tensor<2, data_t> &h_UU,
                                         const chris_t<data_t> &chris) const;
};

#include "Weyl4.impl.hpp"

#endif /* WEYL4_HPP_ */
