import pytest
import sympy

import symfem


@pytest.mark.parametrize(
    "cell, order",
    [
        (c, o)
        for c, m in [
            ("interval", 5),
            ("triangle", 4),
            ("quadrilateral", 4),
            ("tetrahedron", 3),
            ("hexahedron", 3),
            ("prism", 3),
            ("pyramid", 3),
        ]
        for o in range(m)
    ],
)
def test_legendre(cell, order):
    basis = symfem.polynomials.orthonormal_basis(cell, order)
    e = symfem.create_element(cell, "P", order, variant="legendre")
    assert symfem.utils.allequal(e.get_basis_functions(), basis)


@pytest.mark.parametrize(
    "cell, order",
    [
        (c, o)
        for c, m in [("interval", 5), ("quadrilateral", 4), ("hexahedron", 3)]
        for o in range(m)
    ],
)
def test_lobatto(cell, order):
    basis = symfem.polynomials.lobatto_basis(cell, order, False)
    e = symfem.create_element(cell, "P", order, variant="lobatto")
    assert symfem.utils.allequal(e.get_basis_functions()[-len(basis) :], basis)


@pytest.mark.parametrize(
    "cell, order",
    [
        (cell, order)
        for cell, max_order in [("interval", 4), ("triangle", 4), ("tetrahedron", 3)]
        for order in range(max_order + 1)
    ],
)
def test_dune(cell, order):
    if order == 0:
        reference = symfem.create_reference(cell)
        points = [
            [sympy.Rational(1, len(reference.vertices)) for _ in range(reference.tdim)]
        ]
    elif cell == "interval":
        points = [[sympy.Rational(i, order)] for i in range(order + 1)]
    elif cell == "triangle":
        points = [
            [sympy.Rational(i, order), sympy.Rational(j, order)]
            for j in range(order + 1)
            for i in range(order - j + 1)
        ]
    else:
        points = [
            [sympy.Rational(i, order), sympy.Rational(j, order), sympy.Rational(k, order)]
            for k in range(order + 1)
            for j in range(order - k + 1)
            for i in range(order - j - k + 1)
        ]

    element = symfem.create_element(cell, "P", order, variant="dune")
    assert [list(dof.dof_point()) for dof in element.dofs] == points
    assert symfem.utils.allequal(
        element.tabulate_basis(points),
        tuple(tuple(int(i == j) for j in range(len(points))) for i in range(len(points))),
    )


@pytest.mark.parametrize(
    "cell, element_name, order",
    [
        ("triangle", "HHJ", 2),
        ("tetrahedron", "HHJ", 2),
        ("triangle", "AW", 2),
    ],
)
def test_dune_moment_elements(cell, element_name, order):
    element = symfem.create_element(cell, element_name, order, variant="dune")
    assert element.variant == "dune"
