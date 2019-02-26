#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2018-05-21 15:38:32
# @Author  : Your Name (you@example.org)
# @Link    : http://example.org
# @Version : $Id$


class RefPDB:
    '''
    Reference PDB models for full atom structure building
    '''
    def __init__(self):
        self.fname = None
        self.pdb   = None


class OrigamiPDB:
    '''
    PDB class for DNA origami
    '''
    def __init__(self):
        self.origami  = None
        self.residues = []
        self.atoms    = []
        self.hetatms  = []
        self.bonds    = []

    def write_atoms(self, file_handle):
        '''
        Write atoms
        '''
        for atom in self.atoms:
            atom.write(file_handle)

    def write_bonds(self, file_handle):
        '''
        Write bonds
        '''
        for bond in self.bonds:
            bond.write(file_handle)

    def read_pdb(self, fname):
        '''
        Read pdb
        '''
        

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
        self.resSeq     = ''
        self.resName    = ''
        self.nucleotide = None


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

    def write(self, file_handle):
        format_string = ("{0:<6}{1:>5d} {2:>4}{3:1}{4:3}{5:>2}{6:>4d}{7:1}   "
                         "{8:>8.3f}{9:>8.3f}{10:>8.3f}{11:>6.2f}{12:>6.2f}         "
                         "{13:>2}{14:>2}\n")
        self.line  = format_string.format("ATOM",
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


class OrigamiHetatm:
    '''
    COLUMNS       DATA  TYPE     FIELD         DEFINITION
    -----------------------------------------------------------------------
     1 - 6        Record name    "HETATM"
     7 - 11       Integer        serial        Atom serial number.
    13 - 16       Atom           name          Atom name.
    17            Character      altLoc        Alternate location indicator.
    18 - 20       Residue name   resName       Residue name.
    21 - 22       Character      chainID       Chain identifier.
    23 - 26       Integer        resSeq        Residue sequence number.
    27            AChar          iCode         Code for insertion of residues.
    31 - 38       Real(8.3)      x             Orthogonal coordinates for X.
    39 - 46       Real(8.3)      y             Orthogonal coordinates for Y.
    47 - 54       Real(8.3)      z             Orthogonal coordinates for Z.
    55 - 60       Real(6.2)      occupancy     Occupancy.
    61 - 66       Real(6.2)      tempFactor    Temperature factor.
    77 - 78       LString(2)     element       Element symbol; right-justified.
    79 - 80       LString(2)     charge        Charge on the atom.
    '''
    def __init__(self):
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
        self.occupancy  = ''
        self.tempFactor = ''
        self.element    = ''
        self.charge     = ''
        self.color      = ''

    def write(self, file_handle):
        format_string = ("{0:<6}{1:>5d} {2:>4}{3:1}{4:3}{5:>2}{6:>4d}{7:1}   "
                         "{8:>8.3f}{9:>8.3f}{10:>8.3f}{11:>6.2f}{12:>6.2f}         "
                         "{13:>2}{14:>2}\n")
        self.line  = format_string.format("HETATM",
                                          self.serial,
                                          self.name,
                                          self.altLoc,
                                          self.resname,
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
