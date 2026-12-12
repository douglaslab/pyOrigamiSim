"""Built-in release force field: the crossover-strain model.

A run with no force-field flags resolves to these values. Two of them depend on
the caDNAno lattice: the crossover-strain lattice pitch and the base-base
crossover angle. Every other default lives where it is consumed
(``UC3BodySimulation.__init__`` and the ``origamisim.py`` argument parser).
"""

FORCE_FIELD_ID = 'uc3b-20261208'

# Lattice bp/turn used by the crossover-strain rule. The rule's reference is
# 32/3, so an unmodified square-lattice span carries no offset and an
# unmodified 7 bp honeycomb span carries +0.7 deg.
XO_STRAIN_LATTICE_BPT = {'square': 32.0 / 3.0, 'honeycomb': 10.7}
# Equilibrium b-b-cross-angle in radians (95 deg square, 88 deg honeycomb).
BB_CROSS_ANGLE_R0 = {'square': 1.658062789, 'honeycomb': 1.535889742}

GENERIC_LATTICE = 'square'


def resolve_release_lattice(explicit_lattice, detected_lattice):
    """Return the lattice whose release defaults apply.

    An explicit ``--lattice square|honeycomb`` wins. Otherwise the lattice
    detected from the caDNAno file is used. A design whose lattice cannot be
    determined takes the square values, which are the generic 32/3 bp/turn
    slot geometry.
    """
    if explicit_lattice in XO_STRAIN_LATTICE_BPT:
        return explicit_lattice
    if detected_lattice in XO_STRAIN_LATTICE_BPT:
        return detected_lattice
    return GENERIC_LATTICE
