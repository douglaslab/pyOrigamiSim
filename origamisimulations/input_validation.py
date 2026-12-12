#!/usr/bin/env python3
"""Structural preflight for caDNAno simulator inputs.

The simulator is a duplex model.  Reject malformed caDNAno v2 topology and
inputs with no paired scaffold/staple slots before constructing coordinates or
starting HOOMD.  caDNAno 2.5 and v3 payloads are identified here and validated
by their format-specific decoders.
"""

import json


UNUSED = (-1, -1, -1, -1)


class CadnanoInputError(ValueError):
    """The source is not a structurally valid caDNAno input."""


class UnsupportedCadnanoDesignError(CadnanoInputError):
    """The source is valid enough to identify, but outside the model scope."""


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_pointer(pointer, *, label, location, helices, width):
    vh, idx = pointer
    if (vh, idx) == (-1, -1):
        return
    if vh == -1 or idx == -1:
        raise CadnanoInputError(
            'INVALID_POINTER: %s: %s pointer must use either two -1 values '
            'or two concrete indices' % (location, label))
    if vh not in helices:
        raise CadnanoInputError(
            'INVALID_POINTER: %s: %s pointer references missing helix %s'
            % (location, label, vh))
    if idx < 0 or idx >= width:
        raise CadnanoInputError(
            'INVALID_POINTER: %s: %s pointer index %s is outside [0, %s)'
            % (location, label, idx, width))


def _profile_v2(obj):
    vstrands = obj.get('vstrands')
    if not isinstance(vstrands, list):
        raise CadnanoInputError(
            'INVALID_SCHEMA: caDNAno v2 input requires a vstrands array')
    if not vstrands:
        raise UnsupportedCadnanoDesignError(
            'EMPTY_DESIGN: the input contains no virtual helices')

    helices = {}
    occupied_cells = set()
    width = None
    for ordinal, helix in enumerate(vstrands):
        if not isinstance(helix, dict):
            raise CadnanoInputError(
                'INVALID_SCHEMA: vstrands[%d] is not an object' % ordinal)
        for scalar in ('num', 'row', 'col'):
            if not _is_int(helix.get(scalar)):
                raise CadnanoInputError(
                    'INVALID_SCHEMA: vstrands[%d].%s is not an integer'
                    % (ordinal, scalar))
        vh = helix['num']
        cell = (helix['row'], helix['col'])
        if vh in helices:
            raise CadnanoInputError(
                'INVALID_SCHEMA: duplicate virtual-helix number %s' % vh)
        if cell in occupied_cells:
            raise CadnanoInputError(
                'INVALID_SCHEMA: duplicate lattice cell %r' % (cell,))
        helices[vh] = helix
        occupied_cells.add(cell)

        for field in ('scaf', 'stap', 'loop', 'skip'):
            if not isinstance(helix.get(field), list):
                raise CadnanoInputError(
                    'INVALID_SCHEMA: vstrands[%d].%s is not an array'
                    % (ordinal, field))
        local_width = len(helix['scaf'])
        if width is None:
            width = local_width
        if local_width != width:
            raise CadnanoInputError(
                'INVALID_SCHEMA: helix %s scaffold width %s differs from %s'
                % (vh, local_width, width))
        for field in ('stap', 'loop', 'skip'):
            if len(helix[field]) != width:
                raise CadnanoInputError(
                    'INVALID_SCHEMA: helix %s %s width %s differs from %s'
                    % (vh, field, len(helix[field]), width))

    if not width:
        raise UnsupportedCadnanoDesignError(
            'EMPTY_DESIGN: virtual-helix arrays contain no base slots')

    helix_numbers = set(helices)
    duplex_slots = 0
    occupied_strand_slots = 0
    for vh, helix in helices.items():
        for strand in ('scaf', 'stap'):
            for idx, entry in enumerate(helix[strand]):
                location = '%s %s[%s]' % (strand, vh, idx)
                if (not isinstance(entry, list) or len(entry) != 4
                        or not all(_is_int(value) for value in entry)):
                    raise CadnanoInputError(
                        'INVALID_POINTER: %s must contain four integers'
                        % location)
                previous = tuple(entry[:2])
                following = tuple(entry[2:])
                _validate_pointer(
                    previous, label='previous', location=location,
                    helices=helix_numbers, width=width)
                _validate_pointer(
                    following, label='next', location=location,
                    helices=helix_numbers, width=width)
                if following != (-1, -1):
                    back = tuple(helices[following[0]][strand][following[1]][:2])
                    if back != (vh, idx):
                        raise CadnanoInputError(
                            'NONRECIPROCAL_POINTER: %s next pointer is not '
                            'reciprocal' % location)
                if previous != (-1, -1):
                    forward = tuple(helices[previous[0]][strand][previous[1]][2:])
                    if forward != (vh, idx):
                        raise CadnanoInputError(
                            'NONRECIPROCAL_POINTER: %s previous pointer is not '
                            'reciprocal' % location)

        for idx, (loop, skip) in enumerate(zip(helix['loop'], helix['skip'])):
            if not _is_int(loop) or not _is_int(skip):
                raise CadnanoInputError(
                    'INVALID_INSERTION: helix %s[%s] loop/skip values must be '
                    'integers' % (vh, idx))
            if loop < 0 or skip not in (-1, 0):
                raise CadnanoInputError(
                    'INVALID_INSERTION: helix %s[%s] has loop=%s skip=%s'
                    % (vh, idx, loop, skip))
            if (tuple(helix['scaf'][idx]) != UNUSED
                    and tuple(helix['stap'][idx]) != UNUSED):
                duplex_slots += 1

            occupied_strand_slots += int(tuple(helix['scaf'][idx]) != UNUSED)
            occupied_strand_slots += int(tuple(helix['stap'][idx]) != UNUSED)

    if duplex_slots == 0:
        if occupied_strand_slots == 0:
            raise UnsupportedCadnanoDesignError(
                'EMPTY_DESIGN: caDNAno lattice metadata contains no strands')
        raise UnsupportedCadnanoDesignError(
            'NO_DUPLEX: UC3B requires at least one base-paired '
            'scaffold/staple slot')
    return {
        'format': 'v2',
        'virtual_helices': len(vstrands),
        'helix_width_slots': width,
        'duplex_slots': duplex_slots,
    }


def validate_cadnano_input(path):
    """Load and structurally classify one strict-JSON caDNAno input."""
    try:
        with open(path, encoding='utf-8') as handle:
            obj = json.load(handle)
    except json.JSONDecodeError as exc:
        raise CadnanoInputError(
            'INVALID_JSON: strict JSON is required; Python dictionary '
            'literals must be converted explicitly (%s)' % exc) from exc

    if not isinstance(obj, dict):
        raise CadnanoInputError(
            'INVALID_SCHEMA: top-level caDNAno value must be an object')

    parts = obj.get('parts')
    if 'format' in obj and isinstance(parts, list):
        if not parts:
            raise UnsupportedCadnanoDesignError(
                'EMPTY_DESIGN: caDNAno v3 input contains no parts')
        return {'format': 'v3', 'parts': len(parts)}

    vstrands = obj.get('vstrands')
    if isinstance(vstrands, list) and vstrands:
        first = vstrands[0]
        if (isinstance(first, dict) and 'fwd_ss' in first
                and 'rev_ss' in first):
            return {'format': 'c25', 'virtual_helices': len(vstrands)}
        return _profile_v2(obj)
    if isinstance(vstrands, list):
        raise UnsupportedCadnanoDesignError(
            'EMPTY_DESIGN: the input contains no virtual helices')
    raise CadnanoInputError(
        'INVALID_SCHEMA: input is not recognized as caDNAno v2, 2.5, or v3')


def find_same_helix_links(path, min_span=2):
    """List strand links that join non-adjacent positions on one helix.

    A caDNAno v2 strand normally steps one slot along a helix or crosses to
    another helix. A link from one slot to a distant slot on the same helix
    asks the two positions to touch, which a single copy of the design
    usually cannot do: such links typically join neighbouring copies of a
    repeating unit drawn in one file. Returns one record per link, longest
    first, or an empty list for inputs that are not caDNAno v2.
    """
    try:
        with open(path, encoding='utf-8') as handle:
            obj = json.load(handle)
    except (OSError, ValueError):
        return []
    vstrands = obj.get('vstrands') if isinstance(obj, dict) else None
    if not isinstance(vstrands, list):
        return []
    links = []
    for helix in vstrands:
        if not isinstance(helix, dict) or 'fwd_ss' in helix:
            return []
        vh = helix.get('num')
        for strand in ('scaf', 'stap'):
            for idx, entry in enumerate(helix.get(strand) or []):
                if not isinstance(entry, list) or len(entry) != 4:
                    continue
                next_vh, next_idx = entry[2], entry[3]
                if next_vh != vh or not _is_int(next_idx) or next_idx < 0:
                    continue
                span = abs(next_idx - idx)
                if span >= min_span:
                    links.append({
                        'strand': 'scaffold' if strand == 'scaf' else 'staple',
                        'virtual_helix': vh,
                        'from_index': idx,
                        'to_index': next_idx,
                        'span_slots': span,
                    })
    links.sort(key=lambda link: (-link['span_slots'], link['virtual_helix'],
                                 link['from_index']))
    return links


def describe_same_helix_links(links, limit=4):
    """Short text naming the longest same-helix links."""
    shown = ['%s helix %d index %d to %d' % (
        link['strand'], link['virtual_helix'], link['from_index'],
        link['to_index']) for link in links[:limit]]
    if len(links) > limit:
        shown.append('%d more' % (len(links) - limit))
    return ', '.join(shown)
