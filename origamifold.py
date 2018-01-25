#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Date    : 2018-01-24 00:12:32
# @Author  : Your Name (you@example.org)
# @Link    : http://example.org
# @Version : $Id$

import origamisim


class FoldingProtocol:
    '''
    Folding protocol class
    '''
    def __init__(self):
        self.origami         = None
        self.cgrb_simulation = None
        self.rb_simulation   = None
        self.cg3b_simulation = None
        self.cg1b_simulation = None

    def prepare_origami(self):
        '''
        Prepare origami structure
        '''
