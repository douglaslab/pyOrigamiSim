#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2018-05-21 12:25:28
# @Author  : Your Name (you@example.org)
# @Link    : http://example.org
# @Version : $Id$

import yaml
from termcolor import cprint


def parse_sim_parameters(parameter_input):
    '''
    Parse  parameter input
    '''
    # Get the parameter groups
    groups = parameter_input.split('.')

    # Get the functions and its parameters
    parameter_lists = [group.split(':') for group in groups]

    # Create the parameters dictionary
    parameter_dict = {}
    for parameter_list in parameter_lists:
        potential_type = None
        if len(parameter_list) > 0:
            potential_type = parameter_list[0]
            parameter_dict[potential_type] = {}
        else:
            continue
        if len(parameter_list) > 1:
            parameter_dict[potential_type]['k']  = float(parameter_list[1])

        if len(parameter_list) > 2:
            parameter_dict[potential_type]['r0'] = float(parameter_list[2])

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
    elif 'STEP' in text or 'RB' in text or 'CG3B' in text:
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
        args_config = yaml.load(stream)

    # Return argsconfig as dictionary
    return args_config


def assign_dicts(from_dict, to_dict):
    '''
    Assign dictionary items to another dictionary
    '''
    for key, value in from_dict.items():
        to_dict[key] = value