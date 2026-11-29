#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2017-12-09 13:25:51
# @Author  : Tural Aksel (turalaksel@gmail.com)
# @Link    : http://example.org
# @Version : $Id$

import argparse
import os
import sys
import cadnano
from cadnano.document import Document

import origamitools.misctools as misctools
from origamimodels.origami import Origami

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


def main():

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument("-i",   "--input",    type=str,   help="Cadnano json file")
    parser.add_argument("-o",   "--output",   type=str,   help="Output directory", default=None)

    parser.add_argument("-bs",    "--boxscale",   type=float, help="Box scale",                 default=100)
    parser.add_argument("-rbljs", "--rbljscale",  type=float, help="RB LJ box scale",           default=2.0)
    parser.add_argument("-rbljb", "--rbljbuffer", type=float, help="RB LJ box buffer distance", default=10.0)

    parser.add_argument("-cgljs", "--cgljscale",  type=float, help="CG3B LJ box scale",           default=1.0)  #Set to 1.0 for RTX4090 mobile GPU with 16GB memory
    parser.add_argument("-cgljb", "--cgljbuffer", type=float, help="CG3B LJ box buffer distance", default=10.0)

    parser.add_argument("-gpu", "--gpu",      type=int,   help="Id of gpu to run",       default=0)
    parser.add_argument("-cpu", "--cpu", action='store_true', help="For the simulation on CPU")
    parser.add_argument("-vmd", "--vmd",  action='store_true', help="Make IMD connection with VMD")

    parser.add_argument("-maxhours", "--maxhours", type=float, help="Maximum simulation hours", default=1.0)
    parser.add_argument("-verbose", "--verbose", type=int, help="Verbose level", default=0)

    parser.add_argument("-bodyfactor",    "--bodyfactor", type=float, help="Body expansioon coefficient", default=2.0)
    parser.add_argument("-latticefactor", "--latticefactor", type=float, help="Lattice expansioon coefficient", default=1.34)

    parser.add_argument("-nickfactor", "--nickfactor", type=float,
                        help="Nick stiffness factor", default=0.01)

    parser.add_argument("-rb",  "--rb",       type=str, choices=['multi', 'minimize', 'single', 'skip'], default='minimize',
                        help="Rigidbody simulation protocol")
    parser.add_argument("-rbparams", "--rbparams", type=str,
                        help="Potential parameters for rigid body simulation", default='')
    parser.add_argument("-rbcutoff", "--rbcutoff", type=float,
                        help="RB interbody distance cutoff value to end the multistep iteration", default=10.0)
    parser.add_argument("-rbnitr", "--rbnitr", type=int,
                        help="Number of iterations for the RB multistep protocol", default=10)
    parser.add_argument("-rbnsteps", "--rbnsteps", type=int,
                        help="Number of steps for each iteration of RB multistep protocol", default=1e5)
    parser.add_argument("-rbfsteps", "--rbfsteps", type=int,
                        help="Final number of steps for the RB multistep protocol", default=1e5)
    parser.add_argument("-rbport",  "--rbport", type=int, help="RB TCP port to communicate with VMD-IMD", default=10000)
    parser.add_argument("-skiprbfinal", "--skiprbfinal",  action='store_true', help="Skip the final LJ minimization and langevin run for RB")

    parser.add_argument("-cg",  "--cg",       type=str, choices=['single', 'multi', 'minimize', 'short'], default='minimize',
                        help="Coarse grain simulation protocol")
    parser.add_argument("-cgparams", "--cgparams", type=str,
                        help="Potential parameters for coarse-grained simulation", default='')
    parser.add_argument("-geometry", "--geometry", type=str,
                        help="CG3B DNA geometry: a YAML file like parameters/oxdna_geometry.yaml (the default), "
                             "or 'original' for pyOrigamiSim's original geometry", default='')
    parser.add_argument("-cgnitr", "--cgnitr", type=int,
                        help="Number of iterations for the CG3B multistep protocol", default=2)
    parser.add_argument("-cgnsteps", "--cgnsteps", type=int,
                        help="Number of steps for each iteration of CG3B multistep protocol", default=1e6)
    parser.add_argument("-cgfsteps", "--cgfsteps", type=int,
                        help="Final number of steps for the CG3B multistep protocol", default=1e6)
    parser.add_argument("-cgport", "--cgport", type=int, help="CG3B TCP port to communicate with VMD-IMD",
                        default=11000)
    parser.add_argument("-cgtemp", "--cgtemp", type=float, help="CG3B final langevin dynamics temperature in kT",
                        default=1.0)
    parser.add_argument("-cgdistcutoff", "--cgdistcutoff", type=float, help="CG3B far-near distance cutoff",
                        default=5.0)

    parser.add_argument("-noncircular",   "--noncircular",  action='store_true',
                        help="Treat scaffold as non-circular")
    parser.add_argument("-restartcg",   "--restartcg",  action='store_true',
                        help="Restarts CG3B simulation")
    parser.add_argument("-config",   "--config", type=str,   help="YAML format config file", default='')
    parser.add_argument("-fullatom", "--fullatom",  action='store_true',
                        help="Export full atom pdb")

    parser.add_argument("-nosim", "--nosimulation",  action='store_true',
                        help="Do not perform the simulation")

    parser.add_argument("-nodihedral", "--nodihedral",  action='store_true',
                        help="Do not have backbone dihedral potential")

    args = parser.parse_args()

    # Prepare args dict
    args_dict = {'input':       args.input,
                 'output':      args.output,
                 'boxscale':    args.boxscale,
                 'rbljscale':   args.rbljscale,
                 'rbljbuffer':  args.rbljbuffer,
                 'cgljscale':   args.cgljscale,
                 'cgljbuffer':  args.cgljbuffer,
                 'gpu':         args.gpu,
                 'cpu':         args.cpu,
                 'vmd':         args.vmd,
                 'maxhours':    args.maxhours,
                 'verbose':     args.verbose,
                 'nickfactor':  args.nickfactor,
                 'bodyfactor':  args.bodyfactor,
                 'latticefactor': args.latticefactor,
                 'rb':          args.rb,
                 'rbnitr':      args.rbnitr,
                 'rbnsteps':    args.rbnsteps,
                 'rbfsteps':    args.rbfsteps,
                 'rbcutoff':    args.rbcutoff,
                 'rbparams':    args.rbparams,
                 'skiprbfinal': args.skiprbfinal,
                 'cg':          args.cg,
                 'cgnitr':      args.cgnitr,
                 'cgnsteps':    args.cgnsteps,
                 'cgfsteps':    args.cgfsteps,
                 'cgparams':    args.cgparams,
                 'geometry':    args.geometry,
                 'cgtemp':      args.cgtemp,
                 'cgdistcutoff':args.cgdistcutoff,
                 'restartcg':   args.restartcg,
                 'noncircular': args.noncircular,
                 'rbport':      args.rbport,
                 'cgport':      args.cgport,
                 'fullatom':    args.fullatom,
                 'nosimulation':args.nosimulation,
                 'nodihedral':  args.nodihedral
                 }

    # Read config file
    config_dict = {}
    if os.path.isfile(args.config):
        config_dict = misctools.read_yaml_config(args.config)

    # Assign contents of config dictionary to args_dict
    misctools.assign_dicts(config_dict, args_dict)

    # Check if the input file exists
    if args_dict['input'] is None or not os.path.isfile(args_dict['input']):
        parser.print_help()
        sys.exit('Input file does not exist!')

    # Realtime VMD visualization relied on IMD, which was removed in HOOMD-blue 3
    if args_dict['vmd']:
        misctools.color_print('-vmd is not supported with HOOMD-blue >= 3 (IMD was removed). '
                              'Open the *_RB.gsd and *_CG3B.gsd trajectories in VMD (gsd-vmd plugin) or OVITO.')
        args_dict['vmd'] = False

    # Parse the simulation parameters
    rb_sim_parameters    = misctools.parse_sim_parameters(args_dict['rbparams'])
    cg3b_sim_parameters  = misctools.parse_sim_parameters(args_dict['cgparams'])

    # No dihedral
    if args_dict['nodihedral']:
        cg3b_sim_parameters['backbone-dihedral'] = {'k': 0}
        cg3b_sim_parameters['backbone-dihedral-nick'] = {'k': 0}
        
    # Initialize cadnano
    app = cadnano.app()
    doc = app.document = Document()

    # Read cadnano input file
    doc.readFile(args_dict['input'])

    # Parse the structure for simulation
    new_origami = Origami() 
    new_origami.part = doc.activePart()

    new_origami.set_output_directory(args_dict['input'], args_dict['output'])
    new_origami.get_oligos()
    new_origami.set_circularize(not args_dict['noncircular'])
    new_origami.get_scaffolds()
    new_origami.set_soft_far_distance_cutoff(args_dict['cgdistcutoff'])
    new_origami.set_CG3B_geometry(args_dict.get('geometry'))

    # Circularize scaffolds if the scaffold is circular
    if not args_dict['noncircular']:
        new_origami.circularize_scaffolds()

    new_origami.read_oligos()
    new_origami.create_nucleotide_groups()
    new_origami.count_skips_inserts()
    new_origami.incorporate_skips()
    new_origami.incorporate_inserts()
    new_origami.create_connections()
    new_origami.shrink_helices()
    new_origami.cluster_nucleotide_groups()
    new_origami.assign_ssDNA_cluster_groups()
    new_origami.shift_nucleotides()
    new_origami.center_origami()
    new_origami.expand_bodies(args_dict['bodyfactor'])
    new_origami.determine_box_dimensions()
    new_origami.sort_rigid_soft_bodies()
    new_origami.find_central_ssDNA_nucleotides(include_all=False, max_bodies=1)
    new_origami.expand_lattice(args_dict['latticefactor'])
    new_origami.initialize_rigid_bodies()
    new_origami.set_nucleotide_sequences()
    new_origami.set_nucleotide_types()

    # Determine CG3B simulation settings based on the number of dsDNA skips and inserts
    if new_origami.get_dsDNA_skips_inserts() == 0:
        args_dict['cg']     = 'single'
        args_dict['cgnitr'] = 1

    # Set output files
    head, tail      = os.path.split(args_dict['input'])
    root, ext       = os.path.splitext(tail)

    # Simulation output files
    message_output       = new_origami.output_directory+'/'+root+'_messages.txt'
    RB_init_xml          = new_origami.output_directory+'/'+root+'_RB_init.xml'
    RB_init_vmd          = new_origami.output_directory+'/'+root+'_RB_vmd.init'
    RB_init_pdb          = new_origami.output_directory+'/'+root+'_RB_init.pdb'
    RB_init_full_pdb     = new_origami.output_directory+'/'+root+'_RB_init_FULL.pdb'
    RB_init_gsd          = new_origami.output_directory+'/'+root+'_RB_init.gsd'
    RB_restart_filename  = new_origami.output_directory+'/'+root+'_RB_restart.gsd'
    RB_output_filename   = new_origami.output_directory+'/'+root+'_RB.gsd'
    RB_backup_filename   = new_origami.output_directory+'/'+root+'_RB_backup.gsd'
    RB_final_filename    = new_origami.output_directory+'/'+root+'_RB_final.gsd'
    RB_final_pdb         = new_origami.output_directory+'/'+root+'_RB_final.pdb'
    RB_final_full_pdb    = new_origami.output_directory+'/'+root+'_RB_final_FULL.pdb'
    RB_log_filename      = new_origami.output_directory+'/'+root+'_RB.log'

    CG3B_init_xml          = new_origami.output_directory+'/'+root+'_CG3B_init.xml'
    CG3B_init_vmd          = new_origami.output_directory+'/'+root+'_CG3B_vmd.init'
    CG3B_init_pdb          = new_origami.output_directory+'/'+root+'_CG3B_init.pdb'
    CG3B_init_full_pdb     = new_origami.output_directory+'/'+root+'_CG3B_init_FULL.pdb'
    CG3B_init_gsd          = new_origami.output_directory+'/'+root+'_CG3B_init.gsd'
    CG3B_restart_filename  = new_origami.output_directory+'/'+root+'_CG3B_restart.gsd'
    CG3B_final_pdb         = new_origami.output_directory+'/'+root+'_CG3B_final.pdb'
    CG3B_final_full_pdb    = new_origami.output_directory+'/'+root+'_CG3B_final_FULL.pdb'
    CG3B_output_filename   = new_origami.output_directory+'/'+root+'_CG3B.gsd'
    CG3B_backup_filename   = new_origami.output_directory+'/'+root+'_CG3B_backup.gsd'
    CG3B_log_filename      = new_origami.output_directory+'/'+root+'_CG3B.log'

    args_filename        = new_origami.output_directory+'/args.yaml'
    rb_params_filename   = new_origami.output_directory+'/rb_simparams.txt'
    cg3b_params_filename = new_origami.output_directory+'/cg3b_simparams.txt'

    # Write args to args file
    misctools.write_config_file(args_filename, args_dict)

    # Prepare for Rigid-Body simulation
    new_origami.prepare_RB_rigid_body_centers()
    new_origami.prepare_RB_rigid_body_particles()
    new_origami.prepare_RB_harmonic_bonds()
    new_origami.prepare_RB_dummy_bonds()
    new_origami.prepare_RB_special_bonds()
    new_origami.prepare_CG3B_PDB_particles()

    # If full atom option is ON
    if args_dict['fullatom']:
        new_origami.prepare_FULL_PDB_particles()

    # Check the topology of the interbody bonds
    # new_origami.check_interbody_connections()

    # Initialize RB simulation
    RB_simulation         = new_origami.RB_simulation
    RB_simulation.origami = new_origami
    RB_simulation.set_wall_time(args_dict['maxhours'])
    RB_simulation.determine_box_dimensions(args_dict['boxscale'])
    RB_simulation.set_box_dimensions()
    RB_simulation.initialize_relax_md(args_dict['gpu'], args_dict['cpu'], args_dict['verbose'], message_output)
    RB_simulation.set_restart_gsd(RB_restart_filename)
    RB_simulation.set_movie_gsd(RB_output_filename)
    RB_simulation.set_backup_gsd(RB_backup_filename)
    RB_simulation.assign_soft_bodies()
    RB_simulation.estimate_spherical_proj_params()
    RB_simulation.set_skiprbfinal(args_dict['skiprbfinal'])

    # Read simulation parameters
    RB_simulation.read_sim_parameters(rb_sim_parameters)

    # RB simulation part
    if not os.path.isfile(RB_final_filename):

        # If the final file is not generated, start RB simulation
        RB_simulation.make_snapshot()
        RB_simulation.initialize_particles()

        # Create particles and bonds
        RB_simulation.create_rigid_bodies()
        RB_simulation.create_harmonic_bonds()
        RB_simulation.create_dummy_bonds()
        RB_simulation.create_special_pair_bonds()
        RB_simulation.create_special_harmonic_bonds()

        # Store dump settings
        RB_simulation.dump_settings(overwrite_movie=True)

        # Set particle diameters
        RB_simulation.set_particle_diameter()

        # Write simulation parameters
        RB_simulation.write_simulation_parameters(rb_params_filename)

        # Set logger
        RB_simulation.set_logger(RB_log_filename)

        # Export init PDB
        new_origami.export_CG3B_PDB(RB_init_pdb)

        # Full atom export
        if args_dict['fullatom']:
            new_origami.export_FULL_PDB(RB_init_full_pdb)

        # Quit early if no simulation
        if args_dict['nosimulation']:
            sys.exit('No simulation run will be performed!')

        # Set IMD
        if args_dict['vmd']:
            RB_simulation.set_imd(imd_port=args_dict['rbport'])
            # Write init xml
            RB_simulation.make_init_xml(RB_init_xml)
            # Write VMD init
            RB_simulation.make_init_vmd(RB_init_vmd, imd_port=args_dict['rbport'])
            # Write vmd init file
            RB_simulation.start_vmd()

        RB_simulation.expand_simulation(1.0)

        # Make init gsd file
        RB_simulation.make_init_gsd(RB_init_gsd)

        # Take snapshot of the system
        RB_simulation.take_snapshot()

        # Apply folding protocol
        if len(new_origami.rigid_bodies) == 1 or args_dict['rb'] == 'skip':
            None
        elif args_dict['rb'] == 'single':
            RB_simulation.single_step_protocol(box_scale=args_dict['rbljscale'],
                                               buffer_distance=args_dict['rbljbuffer'],
                                               simulation_steps=args_dict['rbnsteps'],
                                               final_steps=args_dict['rbfsteps'])
        elif args_dict['rb'] == 'multi':
            RB_simulation.multi_body_protocol(box_scale=args_dict['rbljscale'],
                                              buffer_distance=args_dict['rbljbuffer'],
                                              num_steps=args_dict['rbnitr'],
                                              bond_tolerance=args_dict['rbcutoff'],
                                              simulation_steps=args_dict['rbnsteps'],
                                              final_steps=args_dict['rbfsteps'])
        elif args_dict['rb'] == 'minimize':
            RB_simulation.minimize_protocol(box_scale=args_dict['rbljscale'],
                                            buffer_distance=args_dict['rbljbuffer'],
                                            num_steps=args_dict['rbnitr'],
                                            bond_tolerance=args_dict['rbcutoff'],
                                            simulation_steps=args_dict['rbnsteps'],
                                            final_steps=args_dict['rbfsteps'])

        # Store the final snapshot
        RB_simulation.make_init_gsd(RB_final_filename)

        if args_dict['vmd']:
            # Kill vmd
            RB_simulation.kill_vmd()

            # Disable IMD
            RB_simulation.disable_imd()

        # Disable logger
        RB_simulation.disable_logger()

    # Update Origami particle positions, velocities and quaternions
    new_origami.update_from_RB_simulation(RB_final_filename)
    new_origami.center_origami()

    # Shift the rigid bodies to create some space between parts
    new_origami.expand_bodies(scale=1.1)
    new_origami.determine_box_dimensions()

    # Export final PDB
    new_origami.update_CG3B_PDB_particles()
    new_origami.export_CG3B_PDB(RB_final_pdb)

    # Full atom option
    if args_dict['fullatom']:
        new_origami.update_FULL_PDB_particles()
        new_origami.export_FULL_PDB(RB_final_full_pdb)

    # Prepare for CG3B simulation
    new_origami.prepare_CG3B_particles()
    new_origami.prepare_CG3B_lj_map()
    new_origami.set_nucleotide_group_connections()
    new_origami.prepare_CG3B_harmonic_bonds()
    new_origami.prepare_CG3B_harmonic_dihedrals()
    new_origami.prepare_CG3B_harmonic_angles()

    # Start the CG3B simulation
    CG3B_simulation         = new_origami.CG3B_simulation
    CG3B_simulation.origami = new_origami
    CG3B_simulation.reinitialize_relax_md()
    CG3B_simulation.determine_box_dimensions()
    CG3B_simulation.set_restart_gsd(CG3B_restart_filename)
    CG3B_simulation.set_movie_gsd(CG3B_output_filename)
    CG3B_simulation.set_backup_gsd(CG3B_backup_filename)
    CG3B_simulation.set_CG3B_pdb_file(CG3B_final_pdb)
    CG3B_simulation.set_temperature(args_dict['cgtemp'])
    CG3B_simulation.set_nickfactor(args_dict['nickfactor'])

    # Full atom option
    if args_dict['fullatom']:
        CG3B_simulation.set_FULL_pdb_file(CG3B_final_full_pdb)

    # Check if the restart or init file exists
    if not args_dict['restartcg'] and os.path.isfile(CG3B_init_gsd) and os.path.isfile(CG3B_restart_filename):
        CG3B_simulation.init_from_gsd(CG3B_init_gsd, CG3B_restart_filename)
    else:
        CG3B_simulation.make_snapshot()
        CG3B_simulation.initialize_particles()
        CG3B_simulation.expand_simulation(1.0)
        CG3B_simulation.make_init_gsd(CG3B_init_gsd)

    # Center particles
    CG3B_simulation.center_particles()

    # Export final PDB
    new_origami.update_from_CG3B_simulation(CG3B_init_gsd)
    new_origami.update_CG3B_PDB_particles()
    new_origami.export_CG3B_PDB(CG3B_init_pdb)

    # Full atom option
    if args_dict['fullatom']:
        new_origami.update_FULL_PDB_particles()
        new_origami.export_FULL_PDB(CG3B_init_full_pdb)

    CG3B_simulation.create_harmonic_bonds()
    CG3B_simulation.create_harmonic_angles()
    CG3B_simulation.create_harmonic_dihedrals()

    CG3B_simulation.set_harmonic_bonds()
    CG3B_simulation.set_harmonic_angles()
    CG3B_simulation.set_harmonic_dihedrals()

    # Set particle diameters
    CG3B_simulation.set_particle_diameter()

    # If restartcg is on overwrite the move
    CG3B_simulation.dump_settings(overwrite_movie=args_dict['restartcg'])
    CG3B_simulation.update_sim_parameters(cg3b_sim_parameters)
    CG3B_simulation.write_simulation_parameters(cg3b_params_filename)

    # Set lj potentials
    CG3B_simulation.set_lj_potentials()

    # Set logger
    CG3B_simulation.set_logger(CG3B_log_filename)

    # Take a snapshot
    CG3B_simulation.take_snapshot()

    # Set IMD
    if args_dict['vmd']:
        CG3B_simulation.set_imd(imd_port=args_dict['cgport'])
        # Write init xml
        CG3B_simulation.make_init_xml(CG3B_init_xml)
        # Write VMD init
        CG3B_simulation.make_init_vmd(CG3B_init_vmd, imd_port=args_dict['cgport'])
        # Write vmd init file
        CG3B_simulation.start_vmd()

    # Expand the system to prevent particle collisions if the system is a single body structure
    if len(new_origami.rigid_bodies) == 1:
        CG3B_simulation.expand_simulation(1.0)

    # Apply the coarse-grained protocol
    if args_dict['cg'] == 'multi':
        CG3B_simulation.multi_step_simulate_protocol(box_scale=args_dict['cgljscale'],
                                                     buffer_distance=args_dict['cgljbuffer'],
                                                     num_steps=args_dict['cgnitr'],
                                                     simulation_steps=args_dict['cgnsteps'],
                                                     final_steps=args_dict['cgfsteps'],
                                                     dt=0.0001)
    elif args_dict['cg'] == 'single':
        CG3B_simulation.single_step_protocol(box_scale=args_dict['cgljscale'],
                                             buffer_distance=args_dict['cgljbuffer'],
                                             num_steps=args_dict['cgnitr'],
                                             simulation_steps=args_dict['cgnsteps'],
                                             final_steps=args_dict['cgfsteps'],
                                             dt=0.001)
    elif args_dict['cg'] == 'minimize':
        CG3B_simulation.multi_step_minimize_protocol(box_scale=args_dict['cgljscale'],
                                                     buffer_distance=args_dict['cgljbuffer'],
                                                     num_steps=args_dict['cgnitr'],
                                                     simulation_steps=args_dict['cgnsteps'],
                                                     final_steps=args_dict['cgfsteps'],
                                                     dt=0.001)
    elif args_dict['cg'] == 'short':
        CG3B_simulation.short_protocol(box_scale=args_dict['cgljscale'],
                                       buffer_distance=args_dict['cgljbuffer'],
                                       simulation_steps=args_dict['cgnsteps'],
                                       final_steps=args_dict['cgfsteps'],
                                       dt=0.001)

    if args_dict['vmd']:
        # Kill vmd
        CG3B_simulation.kill_vmd()
        # Disable IMD
        CG3B_simulation.disable_imd()

    # Disable logger
    CG3B_simulation.disable_logger()


if __name__ == "__main__":
    main()
