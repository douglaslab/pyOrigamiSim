#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PDB export helpers extracted from Origami class.

All functions take an origami instance as their first argument.
"""

import fileio.origamipdb as PDB
from fileio.origamipdb import REFAAA, REFTTT


def export_uc3b_pdb(origami, fname):
    '''
    Export UC3B PDB for the current state
    '''
    f = open(fname, 'w')
    origami.UC3B_PDB.write_atoms(f)
    origami.UC3B_PDB.write_bonds(f)
    f.close()


def export_full_pdb(origami, fname):
    '''
    Export full-atom PDB for the current state
    '''
    origami.FULL_PDB.residues_to_data_frame()
    origami.FULL_PDB.reset_serialId()
    origami.FULL_PDB.write_atoms_df(fname)


def update_uc3b_pdb_particles(origami):
    '''
    Update UC3B particle locations
    '''
    if origami.UC3B_PDB is None:
        prepare_uc3b_pdb_particles(origami)
    else:
        for atom in origami.UC3B_PDB.atoms:
            current_nucleotide = atom.nucleotide
            UC3B_name          = atom.UC3B_name

            # Update the coordinates
            atom.x             = 10.0*current_nucleotide.coordinates[UC3B_name][0]
            atom.y             = 10.0*current_nucleotide.coordinates[UC3B_name][1]
            atom.z             = 10.0*current_nucleotide.coordinates[UC3B_name][2]

        # Cascade to full-atom PDB only when it has been explicitly prepared
        # (i.e. --fullatom). When --fullatom is off, FULL_PDB is None and
        # update_full_pdb_particles() would lazy-init it via
        # prepare_full_pdb_particles(), which loads reference residues for
        # every nucleotide — ~25s of waste on each call. The explicit
        # prepare_FULL_PDB_particles() / update_FULL_PDB_particles() calls
        # in origamisim.py already gate on args_dict['fullatom'].
        if origami.FULL_PDB is not None:
            update_full_pdb_particles(origami)


def update_full_pdb_particles(origami):
    '''
    Update FULL atom pdb
    '''
    if origami.FULL_PDB is None:
        prepare_full_pdb_particles(origami)
    else:
        # Update reference vectors and frames
        origami.update_ref_vectors()

        # Now update the coordinates
        for previous_nucleotide in origami.null_nucleotides_list:

            while previous_nucleotide.next_nucleotide:
                # Get the current nucleotide
                current_nucleotide = previous_nucleotide.next_nucleotide

                # Get current residue
                current_residue = current_nucleotide.residue

                # Get reference residue
                ref_residue = current_nucleotide.ref_residue

                # Get reference frame from reference residue
                ref_frame = ref_residue.get_ref_frame()

                # Set transform matrix for the nucleotide
                current_nucleotide.set_transform_M(ref_frame)

                # Set new coordinates
                current_residue.atoms_df    = ref_residue.transform_xyz(current_nucleotide.transform_M,
                                                                        current_nucleotide.origin_vec)

                # Set atom props
                current_residue.set_atom_props()

                # Update previous nucleotide
                previous_nucleotide = current_nucleotide


def prepare_full_pdb_particles(origami):
    '''
    Prepare full atom PDB
    '''
    # Update reference vectors and frames
    origami.update_ref_vectors()

    # PDB object and initialize the residues
    origami.FULL_PDB = PDB.OrigamiPDB()
    origami.FULL_PDB.residues = []

    for previous_nucleotide in origami.null_nucleotides_list:
        while previous_nucleotide.next_nucleotide:
            # Get the current nucleotide
            current_nucleotide = previous_nucleotide.next_nucleotide

            # Get reference residue
            ref_residue = origami.REF_RES[current_nucleotide.name][current_nucleotide.type]

            # Get reference frame from reference residue
            ref_frame = ref_residue.get_ref_frame()

            # Set transform matrix for the nucleotide
            current_nucleotide.set_transform_M(ref_frame)

            # Create new residue
            new_residue = PDB.OrigamiResidue()
            new_residue.resName     = current_nucleotide.name
            new_residue.type        = current_nucleotide.type
            new_residue.resSeq      = current_nucleotide.UC3B_PDB_resId
            new_residue.chainID     = current_nucleotide.UC3B_PDB_chainId
            new_residue.nucleotide  = current_nucleotide
            new_residue.atoms_df    = ref_residue.transform_xyz(current_nucleotide.transform_M,
                                                                current_nucleotide.origin_vec)
            # Set atom props from residue values
            new_residue.set_atom_props()

            # Assign new residue to nucleotide
            current_nucleotide.residue     = new_residue
            current_nucleotide.ref_residue = ref_residue

            origami.FULL_PDB.residues.append(new_residue)

            # Update previous nucleotide
            previous_nucleotide = current_nucleotide


def prepare_uc3b_pdb_particles(origami):
    '''
    Prepare UC3B PDB particles
    '''
    # Create PDB objects
    origami.UC3B_PDB = PDB.OrigamiPDB()

    # Initialize the atoms list
    origami.UC3B_PDB.atoms    = []

    # Initialize PDB start id
    pdb_serial_id  =  1
    pdb_chain_num  = -1
    one_letter_chain_id = 'S'
    for previous_nucleotide in origami.null_nucleotides_list:
        pdb_residue_id  = 1
        pdb_chain_num  += 1

        # Determine pdb chain id from chain num
        pdb_chain_id = origami.UC3B_PDB.chainnum_to_ID(pdb_chain_num)

        while previous_nucleotide.next_nucleotide:
            # Get the current nucleotide
            current_nucleotide = previous_nucleotide.next_nucleotide

            # Check if nucleotide is ssDNA or dsDNA / PYMOL only reads single character chainID
            if current_nucleotide.nucleotide_group.is_dsDNA():
                one_letter_chain_id = 'D'
            else:
                one_letter_chain_id = 'S'

            # Assign serial ids
            current_nucleotide.UC3B_PDB_serialId["phosphate"] = pdb_serial_id
            current_nucleotide.UC3B_PDB_serialId["base"]      = pdb_serial_id+1
            pdb_serial_id += 2

            # Create two atoms
            new_phosphate = PDB.OrigamiAtom()
            new_phosphate.UC3B_name  = "phosphate"
            new_phosphate.name       = 'P'
            new_phosphate.serial     = current_nucleotide.UC3B_PDB_serialId["phosphate"]
            new_phosphate.resName    = current_nucleotide.name
            new_phosphate.chainID    = one_letter_chain_id
            new_phosphate.resSeq     = pdb_residue_id
            new_phosphate.x          = 10.0*current_nucleotide.coordinates["phosphate"][0]
            new_phosphate.y          = 10.0*current_nucleotide.coordinates["phosphate"][1]
            new_phosphate.z          = 10.0*current_nucleotide.coordinates["phosphate"][2]
            new_phosphate.nucleotide = current_nucleotide
            origami.UC3B_PDB.atoms.append(new_phosphate)

            new_base = PDB.OrigamiAtom()
            new_base.UC3B_name  = "base"
            new_base.name       = 'C'
            new_base.serial     = current_nucleotide.UC3B_PDB_serialId["base"]
            new_base.resName    = current_nucleotide.name
            new_base.chainID    = one_letter_chain_id
            new_base.resSeq     = pdb_residue_id
            new_base.x          = 10.0*current_nucleotide.coordinates["base"][0]
            new_base.y          = 10.0*current_nucleotide.coordinates["base"][1]
            new_base.z          = 10.0*current_nucleotide.coordinates["base"][2]
            new_base.nucleotide = current_nucleotide
            origami.UC3B_PDB.atoms.append(new_base)

            # Assign chain id
            current_nucleotide.UC3B_PDB_chainId = pdb_chain_id

            # Assign residue name
            current_nucleotide.UC3B_PDB_resName  = ' DA'

            # Assign residue id
            current_nucleotide.UC3B_PDB_resId    = pdb_residue_id
            pdb_residue_id += 1

            # Update previous nucleotide
            previous_nucleotide = current_nucleotide

    # Prepare the bonds
    _prepare_uc3b_pdb_bonds(origami)


def _prepare_uc3b_pdb_bonds(origami):
    '''
    Prepare UC3B bonds
    '''
    # Initialize the bonds
    origami.UC3B_PDB.bonds = []

    for previous_nucleotide in origami.null_nucleotides_list:
        while previous_nucleotide.next_nucleotide:
            # Get the current nucleotide
            current_nucleotide = previous_nucleotide.next_nucleotide

            current_phosphate_id = current_nucleotide.UC3B_PDB_serialId["phosphate"]
            current_base_id      = current_nucleotide.UC3B_PDB_serialId["base"]

            # Get the forward connection
            forward_connection = current_nucleotide.forward_connection

            # 1. Create the p-p and p-b bonds
            if forward_connection:

                # Get the simulation particle ids
                next_phosphate_id    = forward_connection.next_nucleotide.UC3B_PDB_serialId["phosphate"]

                # Create new bonds
                new_bonds = PDB.OrigamiBond()
                new_bonds.serial1 = current_phosphate_id
                new_bonds.serial2 = next_phosphate_id
                new_bonds.serial3 = current_base_id

                origami.UC3B_PDB.bonds.append(new_bonds)
            else:
                # Create new bonds
                new_bonds = PDB.OrigamiBond()
                new_bonds.serial1 = current_phosphate_id
                new_bonds.serial2 = current_base_id

                origami.UC3B_PDB.bonds.append(new_bonds)

            # Update previous nucleotide
            previous_nucleotide = current_nucleotide
