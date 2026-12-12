#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Nick-coefficient resolution for the UC3B stage.

The three nick terms (axis bend, base-axis bend, backbone twist) take their
spring constants from three inputs, in ascending priority:

1. ``--nickfactor`` x the resolved parent spring constant,
2. an explicit ``k`` for the nick term in ``-cgparams``,
3. an absolute ``--cg-nick-axis-k`` / ``--cg-nick-bbp-k`` / ``--cg-nick-twist-k``.

All three are folded into the parameter dictionary before the single push to
HOOMD, so the near and far nick coefficients agree and the written parameter
file matches the live tables. The far-potential ramp re-reads the dictionary,
so the dictionary must hold the final values before any stage runs.

This module deliberately imports nothing from HOOMD: the priority chain is
arithmetic and should be testable without a GPU or a simulation object.
"""

from __future__ import annotations


# (nick sim_params key, parent sim_params key, args_dict key for the absolute
#  override, live near coefficient, live far coefficient)
NICK_TERMS = (
    ('axis-angle-nick', 'axis-angle', 'cg_nick_axis_k',
     'axis-angle-near-nick', 'axis-angle-far-nick'),
    ('b-b-p-angle-nick', 'b-b-p-angle', 'cg_nick_bbp_k',
     'b-b-p-angle-near-nick', 'b-b-p-angle-far-nick'),
    ('backbone-dihedral-nick', 'backbone-dihedral', 'cg_nick_twist_k',
     'backbone-dihedral-near-nick', 'backbone-dihedral-far-nick'),
)

NICK_KEYS = tuple(term[0] for term in NICK_TERMS)

# Frozen PUB_R4 resolved nick-to-parent ratios (Extended Data Table 2).
# Used when --nickfactor is not explicitly specified in resolved mode.
DEFAULT_NICK_FACTORS = {
    'axis-angle-nick': 0.1,
    'b-b-p-angle-nick': 0.0,
    'backbone-dihedral-nick': 0.028,
}


def pinned_nick_k_keys(cg_parameters):
    """Nick terms whose spring constant the user pinned through ``-cgparams``.

    Field-level on purpose: ``axis-angle-nick:_:3.14`` pins only ``r0`` and must
    not suppress the ``--nickfactor`` derivation of ``k``.
    """
    if not cg_parameters:
        return frozenset()
    return frozenset(key for key in NICK_KEYS
                     if key in cg_parameters and 'k' in cg_parameters[key])


def resolve_nick_k(sim_params, nick_factor, pinned_keys, overrides):
    """Resolve each nick spring constant by ascending priority.

    1. ``nick_factor`` x the resolved parent spring constant
    2. an explicit ``-cgparams`` pin of that nick term's ``k``
    3. an absolute ``--cg-nick-*-k`` override

    ``sim_params`` is read, never written; the caller decides what to commit.
    """
    resolved = {}
    for nick_key, parent_key, arg_key, _near, _far in NICK_TERMS:
        factor = (DEFAULT_NICK_FACTORS[nick_key]
                  if nick_factor is None else float(nick_factor))
        value = factor * float(sim_params[parent_key]['k'])
        if nick_key in pinned_keys:
            # read_sim_parameters() has already written the pin into sim_params.
            value = float(sim_params[nick_key]['k'])
        override = (overrides or {}).get(arg_key)
        if override is not None:
            value = float(override)
        resolved[nick_key] = value
    return resolved


def absolute_nick_overrides(overrides):
    """The subset of nick terms the caller pinned with an absolute ``k``."""
    return {nick_key: float(overrides[arg_key])
            for nick_key, _parent, arg_key, _near, _far in NICK_TERMS
            if (overrides or {}).get(arg_key) is not None}


def format_nick_state(tag, live, params):
    """One-line diagnostic comparing live HOOMD state to the dictionary.

    Emitted at several protocol points rather than once at startup, because the
    far ramp rewrites coefficients from ``sim_params`` after initialization: a
    single startup line cannot prove the model the production leg actually ran.
    """
    fields = ' '.join(
        'near_%s=%s far_%s=%s dict_%s=%s' %
        (short, repr(float(live.get(near, float('nan')))),
         short, repr(float(live.get(far, float('nan')))),
         short, repr(float(params[nick_key]['k'])))
        for (nick_key, _parent, _arg, near, far), short
        in zip(NICK_TERMS, ('axis_k', 'bbp_k', 'twist_k')))
    return '[nick-resolved] at=%s %s' % (tag, fields)
