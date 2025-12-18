################################################################################
#
# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# SPDX-License-Identifier: MIT
################################################################################

import unittest
import pytest
from rocisa.instruction import SWaitCnt, SBarrier

from Tensile.Components.CMSValidator import verify_packs_start_and_end_at_correct_indices
from cms_validation_base import CMSValidationTestBase


class TestValidatePackBF16(CMSValidationTestBase):
    """
    Validate the Pack instructions present in BF16 kernels.
    Here, the pack commands map to v_perm.
    
    With MatrixInstruction [16,16,32,1] and MIWaveTile=2:
    - MIInputPerThread = 16*32*1/64 = 8
    - num_element_pairs = 8*2/4 = 4
    - Required LRs = 8 (indices 0-7)
    - ExpectedNumPacks = 32
    - num_vmfma = 2*2*(64/32) = 8
    """
    def setUp(self):
        # Use simpler MatrixInstruction for manageable test sizes
        super().setUp()
    
    def validation_function(self, sched, kernel_dict, codePathIdx):
        return verify_packs_start_and_end_at_correct_indices(sched, kernel_dict, codePathIdx)

    def test_NT_passing(self):
        """
        Passing case where pack instructions are issued after the SWaitCnt guaranteeing LRs are complete.
        - 8 LRs per group (LRA0, LRB0)
        - 8 Packs per group (PackA0, PackB0) - testing a subset of the 32 expected
        """
        assert self.num_vmfma == 8
        # TODO: Need to remove 
        assert self.kernel["ExpectedNumPacksA"] == 32
        assert self.kernel["ExpectedNumPacksB"] == 32

        # Schedule: LRs at indices 0-1, wait at 2, Packs at 3-4
        optSchedule = {
            "SYNC": [[2, 5]],
            # 8 LRs for each of A and B (indices 0-7 for each D register)
            "LRA0": [[0, 0, 0, 0, 0, 0, 0, 0]],
            "LRB0": [[0, 0, 0, 0, 0, 0, 0, 0]],
            # 8 Packs for each of A and B (subset of 32 expected)
            "PackA0": [[3, 3, 3, 3, 3, 3, 3, 3]],
            "PackB0": [[3, 3, 3, 3, 3, 3, 3, 3]],
            
            # Second buffer LRs and Packs
            "LRA1": [[4, 4, 4, 4, 4, 4, 4, 4]],
            "LRB1": [[4, 4, 4, 4, 4, 4, 4, 4]],
            "PackA1": [[6, 6, 6, 6, 6, 6, 6, 6]],
            "PackB1": [[6, 6, 6, 6, 6, 6, 6, 6]],
        }

        syncCode = [
            SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1, comment="Wait for LR0s"),

            SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1, comment="Wait for LR1s"),
        ]
        self.validate(optSchedule, syncCode, 1, 2, 2, 0, None)

    def test_NT_fail_too_early(self):
        """
        Failing case where pack instructions are issued before the SWaitCnt guaranteeing LRs are complete.
        """
        assert self.num_vmfma == 8

        # Schedule: LRs at 0-1, Packs at 2 (BEFORE wait at 3)
        optSchedule = {
            "SYNC": [[3, self.num_vmfma-1]],
            # 8 LRs for each of A and B (indices 0-7 for each D register)
            "LRA0": [[0, 0, 0, 0, 1, 1, 1, 1]],
            "LRB0": [[0, 0, 0, 0, 1, 1, 1, 1]],
            # Packs issued BEFORE the SWaitCnt - this should fail
            "PackA0": [[2, 2, 2, 2, 2, 2, 2, 2]],
            "PackB0": [[2, 2, 2, 2, 2, 2, 2, 2]],

            
            "LRA1": [[4, 4, 4, 4, 4, 4, 4, 4]],
            "LRB1": [[4, 4, 4, 4, 4, 4, 4, 4]],
            "PackA1": [[6, 6, 6, 6, 6, 6, 6, 6]],
            "PackB1": [[6, 6, 6, 6, 6, 6, 6, 6]],
        }

        syncCode = [
            SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1, comment="Wait for LR0s"),
            SWaitCnt(dscnt=0, vlcnt=-1, vscnt=-1, comment="Wait for LR1s"),
        ]
        # Packs at index 2 are invalid because LRs are only guaranteed at index 3 (after SWaitCnt)
        self.validate(optSchedule, syncCode, 1, 2, 2, 0, "PackA0 at index 2 is not valid. Must start after index 3.")

    # TODO: NN case
    # TODO: TT case
    # TODO: TN case: should be fine without packs



class TestValidatePackTF32:
    """
    TODO: Implement here later. In TF32 Pack map to different instructions, not all of which are the same.
    """
    pass