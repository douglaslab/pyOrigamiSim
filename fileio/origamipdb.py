#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2018-05-21 15:38:32
# @Author  : Your Name (you@example.org)
# @Link    : http://example.org
# @Version : $Id$

import os
import pandas as pd
import numpy as np
import string

import origamitools.mathtools as mathtools


class OrigamiPDB:
    '''
    PDB class for DNA origami
    '''
    def __init__(self, fname=None, dataframe=None):
        self.origami  = None
        self.residues = []
        self.atoms    = []
        self.bonds    = []

        # Pandas data frame objects
        self.atoms_df = None
        self.bonds_df = None

        # Data column names
        self.column_names    = ['type', 'serial', 'name', 'altLoc', 'resName', 'chainID', 'resSeq', 'iCode',
                                'x', 'y', 'z', 'occupancy', 'tempFactor', 'element', 'charge']
        self.column_formats  = ['U6', 'i4', 'U4', 'U1', 'U3', 'U2', 'i4', 'U1', 'f4', 'f4', 'f4', 'f4', 'f4',
                                'U2', 'U2']
        self.column_dtype    = np.dtype({'formats': self.column_formats,
                                        'names': self.column_names})
        self.write_formatter = "%-6s%5d %4s%1s%3s%2s%4d%1s   %8.3f%8.3f%8.3f%6.2f%6.2f         %2s%2s"

        self.chain_ids       = string.printable[:62]

        # Read file
        if fname is not None and os.path.isfile(fname):
            self.read_pdb(fname)
            self.atoms_to_data_frame()
        elif dataframe is not None:
            self.set_atoms_data(dataframe)

    def chainnum_to_ID(self, chain_num):
        '''
        Convert chain num to ID
        '''

        div, rem = np.divmod(chain_num, len(self.chain_ids))
        pdb_chain_id = self.chain_ids[div]+self.chain_ids[rem]

        return pdb_chain_id

    def reset_serialId(self):
        '''
        Reset serial Id
        '''
        num_rows = self.atoms_df.shape[0]

        self.atoms_df['serial'] = np.arange(num_rows)+1

        # Dont allow serial number higher than 99999
        selected = self.atoms_df['serial'] > 99999
        self.atoms_df.loc[selected, 'serial'] = 99999

    def append(self, other):
        '''
        Append data
        '''
        self.atoms_df = self.atoms_df.append(other.atoms_df)

    def select_by_res(self, chainID=None, resSeq=None):
        '''
        Select the residue
        '''

        # Select by chain ID
        selected_df = self.select_by_chain(chainID)

        if resSeq is not None:
            selected    = selected_df['resSeq'] == resSeq
            selected_df = selected_df.loc[selected, :]

        return selected_df.copy()

    def select_by_chain(self, chainID=None):
        '''
        Select by chain
        '''
        selected_df = self.atoms_df.copy()
        if chainID is not None:
            selected    = selected_df['chainID'] == chainID
            selected_df = selected_df.loc[selected, :]

        return selected_df.copy()

    def select_by_aname(self, chainID=None, resSeq=None, name=None):
        '''
        Select by atom name
        '''
        # Select by residue
        selected_df = self.select_by_res(chainID, resSeq)

        if name is not None:
            selected    = selected_df['name'] == name
            selected_df = selected_df.loc[selected, :]

        return selected_df.copy()

    def set_atoms_data(self, data):
        '''
        Set atoms data
        '''
        self.atoms_df = data.copy()

    def atoms_to_data_frame(self):
        '''
        Create data frame from atoms
        '''
        data = []
        for atom in self.atoms:
            data.append(atom.get_columns())

        data = np.array(data, dtype=self.column_dtype)

        # Create atoms data frame
        self.atoms_df = pd.DataFrame(data, columns=self.column_names)

    def residues_to_data_frame(self):
        '''
        Create data frame from residues
        '''
        data = []
        for residue in self.residues:
            data.append(residue.atoms_df)

        self.atoms_df = pd.concat(data)

    def write_atoms(self, file_handle):
        '''
        Write atoms
        '''
        for atom in self.atoms:
            atom.write(file_handle)

    def write_atoms_df(self, fname):
        '''
        Write the data frame
        '''
        # Save file
        np.savetxt(fname, self.atoms_df[self.column_names].values, fmt=self.write_formatter, comments='')

    def write_bonds(self, file_handle):
        '''
        Write bonds
        '''
        for bond in self.bonds:
            bond.write(file_handle)

    def is_line_atom(self, line):
        '''
        Is line atom
        '''
        if len(line) > 3 and line[:4] == 'ATOM':
            return True
        else:
            return False

    def is_line_hetatm(self, line):
        '''
        Is line hetatm
        '''
        if len(line) > 5 and line[:6] == 'HETATM':
            return True
        else:
            return False

    def read_pdb(self, fname, heavy_only=True):
        '''
        Read pdb
        '''
        f = open(fname, 'r')
        lines = f.readlines()
        f.close()

        # Initialize atom list
        self.atoms = []

        # Iterate over each line
        for line in lines:
            if self.is_line_atom(line) or self.is_line_hetatm(line):
                new_atom = OrigamiAtom()
                new_atom.read(line)
                if heavy_only and new_atom.is_heavy():
                    self.atoms.append(new_atom)
                elif not heavy_only:
                    self.atoms.append(new_atom)


class RefDNA(OrigamiPDB):
    '''
    Reference DNA pdb object
    '''
    def __init__(self, fname=None, chainID=None, resSeq=None):
        super().__init__(fname)

        self.axis_vec = np.array([0, 0, 1], dtype=np.float64)
        self.origin   = np.array([0, 0, 0], dtype=np.float64)
        self.radius   = None

        # Pivot atom name
        self.pivot_name = "C3'"

        # Complementary reference
        self.comp_ref   = None

    def fit_cylinder(self, axis=[0, 0, 1]):
        '''
        Fit cylinder to reference DNA structure to determine the axis origin and axis direction
        '''
        selected_df = self.select_by_aname(name=self.pivot_name)
        xyz = selected_df[['x', 'y', 'z']].values

        # Fit to cylinder
        result_radius, result_origin, result_axis = mathtools.fit_cylinder_func(xyz, axis)

        # Assign the new results
        self.axis_vec = result_axis.copy()
        self.origin   = result_origin.copy()
        self.radius   = result_radius

    def prepare_ref(self):
        '''
        Prepare reference
        '''
        self.fit_cylinder()
        self.center_atoms()
        self.set_all_residues()

    def center_atoms(self):
        '''
        Center the reference structure
        '''
        self.atoms_df[['x', 'y', 'z']] -= self.origin

        # Reset origin
        self.origin = np.zeros(3)

    def set_all_residues(self):
        '''
        Set reference frame for all
        '''
        self.set_5prime_res()
        self.set_Int_res()
        self.set_3prime_res()

    def create_new_residue(self, chainID, resSeq):
        '''
        Create new residue
        '''
        new_residue   = OrigamiResidue()

        # Set atoms data frame
        selected_rows        = (self.atoms_df['chainID'] == chainID) & (self.atoms_df['resSeq'] == resSeq)
        new_residue.atoms_df = self.atoms_df.loc[selected_rows,:].copy()

        # Set the vectors
        selected_row = (self.atoms_df['chainID'] == chainID) & (self.atoms_df['resSeq'] == resSeq) & (self.atoms_df['name'] == self.pivot_name) 

        new_residue.axis_vec  = self.axis_vec
        new_residue.base_vec  = mathtools.unit_vector(self.atoms_df.loc[selected_row,['x', 'y', 'z']].values.tolist())
        new_residue.ortho_vec = mathtools.unit_vector((np.cross(new_residue.axis_vec, new_residue.base_vec))) 

        # Set reference frame
        new_residue.ref_frame = np.vstack((new_residue.axis_vec, new_residue.base_vec, new_residue.ortho_vec))

        return new_residue

    def set_5prime_res(self):
        '''
        Set the 5prime nucleotide
        '''
        self.Fprime_res = self.create_new_residue(chainID='S', resSeq=1)

    def set_Int_res(self):
        '''
        Set internal nucleotide
        '''
        self.Int_res = self.create_new_residue(chainID='S', resSeq=2)

    def set_3prime_res(self):
        '''
        Set the 5prime nucleotide
        '''
        self.Tprime_res = self.create_new_residue(chainID='S', resSeq=3)


class OrigamiModel:
    '''
    COLUMNS        DATA  TYPE    FIELD          DEFINITION
    ---------------------------------------------------------------------------------------
     1 -  6        Record name   "MODEL "
    11 - 14        Integer       serial         Model serial number.
    '''
    def __init__(self):
        self.serial = None
        self.line   = ''

    def write(self, file_handle):
        self.line = "{0:<6}    {1:>4d}\n".format("MODEL", self.serial)
        file_handle.write(self.line)


class OrigamiEndModel:
    '''
    COLUMNS       DATA  TYPE     FIELD        DEFINITION
    ------------------------------------------------------------------
    1 - 6         Record name   "ENDMDL"
    '''
    def __init__(self):
        self.serial = None

    def write(self, file_handle):
        self.line = "{0:<6}\n".format("ENDMDL")
        file_handle.write(self.line)


class OrigamiTer:
    '''
    COLUMNS        DATA  TYPE    FIELD           DEFINITION
    -------------------------------------------------------------------------
     1 -  6        Record name   "TER   "
     7 - 11        Integer       serial          Serial number.
    18 - 20        Residue name  resName         Residue name.
    21 - 22        Character     chainID         Chain identifier.
    23 - 26        Integer       resSeq          Residue sequence number.
    27             AChar         iCode           Insertion code.
    '''
    def __init__(self):
        self.serial  = ''
        self.resName = ''
        self.chainID = ''
        self.resSeq  = ''
        self.iCode   = ''

    def write(self, file_handle):
        self.line = "{0:<6}{1:>5d}      {2:3}{3:>2}{4:>4d}{5:1}\n".format("TER",
                                                                          self.serial,
                                                                          self.resName,
                                                                          self.chainID,
                                                                          self.resSeq,
                                                                          self.iCode)


class OrigamiResidue:
    '''
    Class for Origami Residue
    '''
    def __init__(self):
        self.atoms      = {}
        self.atoms_df   = None
        self.resSeq     = ''
        self.resName    = ''
        self.chainID    = None
        self.nucleotide = None
        self.ref_frame  = None
        self.axis_vec   = None
        self.base_vec   = None
        self.ortho_vec  = None
        self.origin     = None

    def set_atom_props(self):
        '''
        Set atom props from residue values
        '''
        if self.chainID is not None:
            self.atoms_df['chainID'] = self.chainID

        if self.resSeq is not None:
            self.atoms_df['resSeq'] = self.resSeq

        if self.resName is not None:
            self.atoms_df['resName'] = self.resName

    def get_atoms_df(self):
        '''
        Get atoms df
        '''
        return self.atoms_df.copy()

    def get_ref_frame(self):
        '''
        Get ref frame
        '''
        return self.ref_frame

    def rotate_xyz(self, M):
        '''
        Transform xyz
        '''
        copy_atoms_df = self.atoms_df.copy()
        copy_atoms_df[['x', 'y', 'z']] = np.matmul(copy_atoms_df[['x', 'y', 'z']], M)

        return copy_atoms_df

    def transform_xyz(self, M, vec):
        '''
        Transfrom xyz
        '''
        copy_atoms_df = self.atoms_df.copy()
        copy_atoms_df[['x', 'y', 'z']]  = np.matmul(copy_atoms_df[['x', 'y', 'z']], M)
        copy_atoms_df[['x', 'y', 'z']] += vec

        return copy_atoms_df

    def translate_xyz(self, vec):
        '''
        Translate residues
        '''
        copy_atoms_df = self.atoms_df.copy()
        copy_atoms_df[['x', 'y', 'z']] += vec

        return copy_atoms_df


class OrigamiAtom:
    '''
    COLUMNS        DATA  TYPE    FIELD        DEFINITION
    -------------------------------------------------------------------------------------
     1 -  6        Record name   "ATOM  "
     7 - 11        Integer       serial       Atom  serial number.
    13 - 16        Atom          name         Atom name.
    17             Character     altLoc       Alternate location indicator.
    18 - 20        Residue name  resName      Residue name.
    21 - 22        Character     chainID      Chain identifier.
    23 - 26        Integer       resSeq       Residue sequence number.
    27             AChar         iCode        Code for insertion of residues.
    31 - 38        Real(8.3)     x            Orthogonal coordinates for X in Angstroms.
    39 - 46        Real(8.3)     y            Orthogonal coordinates for Y in Angstroms.
    47 - 54        Real(8.3)     z            Orthogonal coordinates for Z in Angstroms.
    55 - 60        Real(6.2)     occupancy    Occupancy.
    61 - 66        Real(6.2)     tempFactor   Temperature  factor.
    77 - 78        LString(2)    element      Element symbol, right-justified.
    79 - 80        LString(2)    charge       Charge  on the atom.
    '''
    def __init__(self):
        self.type       = 'ATOM'
        self.serial     = ''
        self.name       = ''
        self.altLoc     = ''
        self.resName    = ''
        self.chainID    = ''
        self.resSeq     = ''
        self.iCode      = ''
        self.x          = ''
        self.y          = ''
        self.z          = ''
        self.xyz        = ''
        self.occupancy  = 1
        self.tempFactor = 1
        self.element    = ''
        self.charge     = ''
        self.color      = ''

        self.nucleotide = None

    def is_heavy(self):
        '''
        Check if it is a heavy atom
        '''
        if 'H' in self.name:
            return False
        else:
            return True

    def get_columns(self):
        '''
        Get the columns
        '''
        return (self.type, self.serial, self.name, self.altLoc, self.resName, self.chainID, self.resSeq,
                self.iCode, self.x, self.y, self.z, self.occupancy, self.tempFactor, self.element,
                self.charge)

    def read(self, line):
        '''
        Read a single ATOM line from a file handle
        '''
        # Convert the line to 80 char lenght string
        pdb_line = '{:<80}'.format(line)
        if pdb_line[:4] == 'ATOM' or pdb_line[:6] == 'HETATM':
            self.type      = pdb_line[:6].strip()
            self.serial    = int(pdb_line[6:11])
            self.name      = pdb_line[12:16].strip()
            self.altLoc    = pdb_line[16]
            self.resName   = pdb_line[17:20].strip()
            self.chainID   = pdb_line[20:22].strip()
            self.resSeq    = int(pdb_line[22:26])
            self.iCode     = pdb_line[26]
            self.x         = float(pdb_line[30:38])
            self.y         = float(pdb_line[38:46])
            self.z         = float(pdb_line[46:54])
            self.occupancy = float(pdb_line[54:60])
            self.tempFactor= float(pdb_line[60:66])
            self.element   = pdb_line[76:78]
            self.charge    = pdb_line[78:80]

    def write(self, file_handle):
        format_string = ("{0:<6}{1:>5d}  {2:<3}{3:1} {4:<3}{5:>1}{6:>4d}{7:1}   "
                         "{8:>8.3f}{9:>8.3f}{10:>8.3f}{11:>6.2f}{12:>6.2f}         "
                         "{13:>2}{14:>2}\n")
        self.line  = format_string.format(self.type,
                                          self.serial,
                                          self.name,
                                          self.altLoc,
                                          self.resName,
                                          self.chainID,
                                          self.resSeq,
                                          self.iCode,
                                          self.x, self.y, self.z,
                                          self.occupancy,
                                          self.tempFactor,
                                          self.element,
                                          self.charge)
        file_handle.write(self.line)


class OrigamiBond:
    '''
    Bond class for DNA origami

    COLUMNS       DATA  TYPE      FIELD        DEFINITION
    -------------------------------------------------------------------------
     1 -  6        Record name    "CONECT"
     7 - 11        Integer        serial       Atom  serial number
    12 - 16        Integer        serial       Serial number of bonded atom
    17 - 21        Integer        serial       Serial number of bonded atom
    22 - 26        Integer        serial       Serial number of bonded atom
    27 - 31        Integer        serial       Serial number of bonded atom
    '''
    def __init__(self):
        self.serial1 = ''
        self.serial2 = ''
        self.serial3 = ''
        self.serial4 = ''
        self.serial5 = ''

    def write(self, file_handle):
        format_string = "{0:<6}{1:>5}{2:>5}{3:>5}{4:>5}{5:>5}\n"
        self.line = format_string.format("CONECT",
                                         self.serial1,
                                         self.serial2,
                                         self.serial3,
                                         self.serial4,
                                         self.serial5)
        file_handle.write(self.line)


# Get scripts path
REFDIR = os.path.dirname(os.path.abspath(__file__))

# Create the data structures for full atom construction
REFAAA = RefDNA(REFDIR+'/AAA.pdb')
REFTTT = RefDNA(REFDIR+'/TTT.pdb')
REFCCC = RefDNA(REFDIR+'/CCC.pdb')
REFGGG = RefDNA(REFDIR+'/GGG.pdb')

REFAAA.prepare_ref()
REFTTT.prepare_ref()
REFCCC.prepare_ref()
REFGGG.prepare_ref()
