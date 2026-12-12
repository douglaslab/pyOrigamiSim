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


_HY36_DIGITS_UPPER = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
_HY36_DIGITS_LOWER = '0123456789abcdefghijklmnopqrstuvwxyz'


def _encode_pure(digits, value):
    '''
    Represent a non-negative value in base len(digits)
    '''
    if value == 0:
        return digits[0]

    out = []
    base = len(digits)
    while value:
        value, remainder = divmod(value, base)
        out.append(digits[remainder])

    return ''.join(reversed(out))


def hy36encode(width, value):
    '''
    Encode an integer into a fixed-width PDB field using hybrid-36.

    Plain decimal while it fits (serial up to 99999, resSeq up to 9999), then
    upper-case base 36, then lower-case. PDB columns are fixed width, so an
    unencoded resSeq of 10000 needs a fifth character and pushes every later
    field one column right — silently corrupting the coordinate columns for any
    design with more than 9999 residues.
    '''
    value = int(value)

    if value >= 1 - 10**(width - 1):
        if value < 10**width:
            return '%*d' % (width, value)

        value -= 10**width
        if value < 26 * 36**(width - 1):
            return _encode_pure(_HY36_DIGITS_UPPER, value + 10 * 36**(width - 1))

        value -= 26 * 36**(width - 1)
        if value < 26 * 36**(width - 1):
            return _encode_pure(_HY36_DIGITS_LOWER, value + 10 * 36**(width - 1))

    raise ValueError('value does not fit a hybrid-36 field of width %d' % width)


def _decode_pure(digits, text):
    '''
    Decode a base-N string using the supplied digit alphabet
    '''
    lookup = dict((digit, index) for index, digit in enumerate(digits))
    value = 0
    for character in text:
        if character not in lookup:
            raise ValueError('invalid hybrid-36 digit %r' % character)
        value = value * len(digits) + lookup[character]
    return value


def hy36decode(width, text):
    '''
    Decode a fixed-width decimal or hybrid-36 PDB integer field.
    '''
    text = str(text)
    if len(text) != width:
        raise ValueError('hybrid-36 field has width %d, expected %d'
                         % (len(text), width))
    first = text[0]
    if first in ' -+0123456789':
        return int(text)
    if first in _HY36_DIGITS_UPPER[10:]:
        return (_decode_pure(_HY36_DIGITS_UPPER, text)
                - 10 * 36**(width - 1) + 10**width)
    if first in _HY36_DIGITS_LOWER[10:]:
        return (_decode_pure(_HY36_DIGITS_LOWER, text)
                + 16 * 36**(width - 1) + 10**width)
    raise ValueError('invalid hybrid-36 field %r' % text)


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
        # serial and resSeq are written as strings because write_atoms_df
        # hybrid-36 encodes them; %d would overflow their fixed-width columns.
        self.write_formatter = "%-6s%5s %4s%1s%3s%2s%4s%1s   %8.3f%8.3f%8.3f%6.2f%6.2f         %2s%2s"

        self.chain_ids       = string.printable[:62]

        # Read file
        if fname is not None and os.path.isfile(fname):
            self.read_pdb(fname)
            self.atoms_to_data_frame()
        elif dataframe is not None:
            self.set_atoms_data(dataframe)

    def chainnum_to_ID(self, chain_num):
        '''
        Convert a chain number to the legacy two-character PDB label.

        The simulation uses this label only when exporting optional PDB
        records.  A PDB record has finite chain-label capacity, while valid
        caDNAno assemblies can contain more than ``62**2`` disconnected
        strands (for example, replicated barrel designs).  Reuse labels after
        exhausting the field instead of aborting coordinate construction;
        strand identity inside the simulation is carried by the topology, not
        by this visualization label.
        '''
        chain_num = int(chain_num)
        if chain_num < 0:
            raise ValueError('chain number must be non-negative')
        capacity = len(self.chain_ids) ** 2
        div, rem = np.divmod(chain_num % capacity, len(self.chain_ids))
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
        # Hybrid-36 encode the two integer columns whose PDB fields are too
        # narrow for large structures. Designs above 9999 residues are the
        # common case here (126hb has ~15000), and without this their
        # coordinate columns are shifted and unparseable.
        out_df = self.atoms_df[self.column_names].copy()
        out_df['serial'] = [hy36encode(5, value) for value in out_df['serial']]
        out_df['resSeq'] = [hy36encode(4, value) for value in out_df['resSeq']]

        # Save file
        np.savetxt(fname, out_df.values, fmt=self.write_formatter, comments='')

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
        Create new residue centered axially on its Watson-Crick base-pair plane
        with an exact right-handed SO(3) reference frame aligned to UC3B
        minor-groove phosphate placement (-60 deg around +axis_vec from the
        minor-groove C1' bisector).
        '''
        new_residue   = OrigamiResidue()

        # Set atoms data frame
        selected_rows        = (self.atoms_df['chainID'] == chainID) & (self.atoms_df['resSeq'] == resSeq)
        new_residue.atoms_df = self.atoms_df.loc[selected_rows,:].copy()

        axis_vec = mathtools.unit_vector(self.axis_vec)
        pair_chain = 'A' if chainID == 'S' else 'S'
        pair_resSeq = 4 - resSeq
        c1_self_rows = (self.atoms_df['chainID'] == chainID) & (self.atoms_df['resSeq'] == resSeq) & (self.atoms_df['name'] == "C1'")
        c1_pair_rows = (self.atoms_df['chainID'] == pair_chain) & (self.atoms_df['resSeq'] == pair_resSeq) & (self.atoms_df['name'] == "C1'")

        if np.any(c1_self_rows) and np.any(c1_pair_rows):
            c1_self = self.atoms_df.loc[c1_self_rows, ['x', 'y', 'z']].values[0].astype(np.float64)
            c1_pair = self.atoms_df.loc[c1_pair_rows, ['x', 'y', 'z']].values[0].astype(np.float64)
            z_offset = 0.5 * (np.dot(c1_self, axis_vec) + np.dot(c1_pair, axis_vec))
            new_residue.atoms_df[['x', 'y', 'z']] -= z_offset * axis_vec
            minor_sum = c1_self + c1_pair
            minor_perp = minor_sum - np.dot(minor_sum, axis_vec) * axis_vec
            minor_hat = mathtools.unit_vector(minor_perp)
            base_vec = mathtools.unit_vector(
                0.5 * minor_hat - (0.5 * np.sqrt(3.0)) * np.cross(axis_vec, minor_hat)
            )
        else:
            selected_row = (self.atoms_df['chainID'] == chainID) & (self.atoms_df['resSeq'] == resSeq) & (self.atoms_df['name'] == self.pivot_name)
            pivot_xyz = self.atoms_df.loc[selected_row, ['x', 'y', 'z']].values[0].astype(np.float64)
            new_residue.atoms_df[['x', 'y', 'z']] -= np.dot(pivot_xyz, axis_vec) * axis_vec
            pivot_perp = pivot_xyz - np.dot(pivot_xyz, axis_vec) * axis_vec
            base_vec = mathtools.unit_vector(pivot_perp)

        new_residue.axis_vec  = axis_vec
        new_residue.base_vec  = base_vec
        new_residue.ortho_vec = mathtools.unit_vector(np.cross(new_residue.axis_vec, new_residue.base_vec))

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
        self.line = "{0:<6}{1:>5s}      {2:3}{3:>2}{4:>4s}{5:1}\n".format(
            "TER",
            hy36encode(5, self.serial),
            self.resName,
            self.chainID,
            hy36encode(4, self.resSeq),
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
            self.serial    = hy36decode(5, pdb_line[6:11])
            self.name      = pdb_line[12:16].strip()
            self.altLoc    = pdb_line[16]
            self.resName   = pdb_line[17:20].strip()
            self.chainID   = pdb_line[20:22].strip()
            self.resSeq    = hy36decode(4, pdb_line[22:26])
            self.iCode     = pdb_line[26]
            self.x         = float(pdb_line[30:38])
            self.y         = float(pdb_line[38:46])
            self.z         = float(pdb_line[46:54])
            self.occupancy = float(pdb_line[54:60])
            self.tempFactor= float(pdb_line[60:66])
            self.element   = pdb_line[76:78]
            self.charge    = pdb_line[78:80]

    def write(self, file_handle):
        # export_uc3b_pdb calls this object writer, rather than the dataframe
        # writer above. Encode here as well so the production UC3B path keeps
        # fixed PDB columns once a chain exceeds residue 9999.
        format_string = ("{0:<6}{1:>5s}  {2:<3}{3:1} {4:<3}{5:>1}{6:>4s}{7:1}   "
                         "{8:>8.3f}{9:>8.3f}{10:>8.3f}{11:>6.2f}{12:>6.2f}         "
                         "{13:>2}{14:>2}\n")
        self.line  = format_string.format(self.type,
                                          hy36encode(5, self.serial),
                                          self.name,
                                          self.altLoc,
                                          self.resName,
                                          self.chainID,
                                          hy36encode(4, self.resSeq),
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
