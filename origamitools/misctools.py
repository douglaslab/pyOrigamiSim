#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2018-05-21 12:25:28
# @Author  : Your Name (you@example.org)
# @Link    : http://example.org
# @Version : $Id$

import os
import time as _time
import yaml
from termcolor import cprint


# ---- Phase telemetry ---------------------------------------------------------
# Enabled when ORIGAMISIM_PROFILE=1. Prints [T+Xs] [+Δs] <phase> to stderr
# so it shows up in SLURM logs alongside normal output.
_PHASE_T0 = _time.time()
_PHASE_LAST = _PHASE_T0
_PROFILE_ENABLED = os.environ.get('ORIGAMISIM_PROFILE', '1') != '0'
_STAGE_TIMING_TSV = os.environ.get('ORIGAMISIM_STAGE_TIMING_TSV')
_STAGE_FIELDS = (
    'stage',
    'seconds',
    'requested_steps',
    'executed_steps',
    'call_index',
    'include_crossover',
    'status',
)


def time_event(label):
    '''Log a phase-boundary event with wall-clock timing.

    Format: [T+Xs] [+Δs] <label>
    where T is total elapsed since process start and Δ is time since
    previous time_event call.
    '''
    global _PHASE_LAST
    if not _PROFILE_ENABLED:
        return
    now = _time.time()
    total = now - _PHASE_T0
    delta = now - _PHASE_LAST
    _PHASE_LAST = now
    import sys
    print(f'[T+{total:8.2f}s] [+{delta:6.2f}s] PHASE: {label}', flush=True)


def stage_start():
    '''Return a monotonic timestamp for optional stage timing.'''
    return _time.perf_counter()


def stage_end(stage, started, requested_steps='', executed_steps='',
              call_index='', include_crossover='', status='ok'):
    '''Append one common-schema stage timing row when explicitly requested.'''
    if not _STAGE_TIMING_TSV:
        return
    import csv
    path = os.path.abspath(_STAGE_TIMING_TSV)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    row = {
        'stage': stage,
        'seconds': '%.9f' % (_time.perf_counter() - started),
        'requested_steps': requested_steps,
        'executed_steps': executed_steps,
        'call_index': call_index,
        'include_crossover': include_crossover,
        'status': status,
    }
    with open(path, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=_STAGE_FIELDS,
                                delimiter='\t', lineterminator='\n')
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def parse_sim_parameters(parameter_input):
    '''
    Parse parameter input.

    Format: potential_type:k:r0/potential_type:k:r0
    Groups separated by '/'. Use '_' as a sentinel to skip k or r0
    (e.g. 'el-p-p:_:1.5').
    '''
    if not parameter_input:
        return {}

    groups = parameter_input.split('/')

    # Get the functions and its parameters
    parameter_lists = [group.split(':') for group in groups]

    # Create the parameters dictionary
    parameter_dict = {}
    for parameter_list in parameter_lists:
        if len(parameter_list) > 5:
            raise ValueError(
                'Too many fields in simulation parameter %r; expected '
                'potential:k:r0[:delta[:g]]' % ':'.join(parameter_list))
        potential_type = None
        if len(parameter_list) > 0 and parameter_list[0]:
            potential_type = parameter_list[0]
            if potential_type in parameter_dict:
                raise ValueError(
                    'Duplicate simulation parameter term %r' % potential_type)
            parameter_dict[potential_type] = {}
        else:
            raise ValueError('Simulation parameter name cannot be empty')
        if len(parameter_list) > 1:
            if parameter_list[1] != '_':
                parameter_dict[potential_type]['k']  = float(parameter_list[1])

        if len(parameter_list) > 2:
            if parameter_list[2] != '_':
                parameter_dict[potential_type]['r0'] = float(parameter_list[2])

        # Fields 3 (delta: soft-cap width) and 4 (the shelved geometry-scale
        # syntax) are parsed for compatibility. Strict simulation-parameter
        # validation accepts them only when the selected live term exposes the
        # corresponding field; the unimplemented geometry scale is rejected.
        if len(parameter_list) > 3:
            if parameter_list[3] != '_':
                parameter_dict[potential_type]['delta'] = float(parameter_list[3])

        if len(parameter_list) > 4:
            if parameter_list[4] != '_':
                parameter_dict[potential_type]['g'] = float(parameter_list[4])

    return parameter_dict


def write_input_parameters(fname, args_dict):
    '''
    Write input parameters
    '''
    f = open(fname, 'w')

    for key, value in sorted(args_dict.items(), key=lambda x: x[0]):
        f.write('%-10s: %-10s\n' % (key, value))

    f.close()


def write_config_file(fname, args_dict):
    '''
    Dump parameters into ymal config file
    '''
    with open(fname, 'w') as outfile:
        yaml.dump(args_dict, outfile, default_flow_style=False)


def color_print(text, foreground_color='white', background_color='on_red', end='\n'):
    if 'PROTOCOL' in text:
        foreground_color = None
        background_color = 'on_white'
    elif 'STEP' in text or 'RB' in text or 'UC3B' in text:
        foreground_color = 'grey'
        background_color = 'on_white'
    elif 'dimensions' in text:
        foreground_color = 'magenta'
        background_color = None
    elif 'POTENTIALS' in text or 'OFF' in text or 'EPSILON' in text:
        foreground_color = 'cyan'
        background_color = None
    cprint(text, foreground_color, background_color, attrs=['bold'], end=end)


def read_yaml_config(config_file):
    '''
    Read yaml config file
    '''
    args_config = {}
    with open(config_file, 'r') as stream:
        args_config = yaml.safe_load(stream)

    # Return argsconfig as dictionary
    return args_config


def assign_dicts(from_dict, to_dict):
    '''
    Assign dictionary items to another dictionary
    '''
    for key, value in from_dict.items():
        to_dict[key] = value
