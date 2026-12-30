# Copyright 2021 qclib project.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the quantum fractional Hartley transform."""

from unittest import TestCase

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator, Statevector

from qclib.transform import Qfrht


def _hartley(size):
    """Normalized Hartley matrix computed directly from the real kernel."""
    indices = np.arange(size)
    angles = (2 * np.pi / size) * np.outer(indices, indices)
    return (np.cos(angles) + np.sin(angles)) / np.sqrt(size)


class TestQfrht(TestCase):
    """Check the complete output, including the ancilla register."""

    def test_integer_and_fractional_orders(self):
        for num_targets in (1, 2, 3):
            size = 2**num_targets
            identity = np.eye(size)
            hartley = _hartley(size)
            for alpha in (0, 1, 2, 0.5, -0.25):
                with self.subTest(num_targets=num_targets, alpha=alpha):
                    phase = np.exp(1j * np.pi * alpha)
                    expected = (identity + hartley + phase * (identity - hartley)) / 2
                    # Only the columns with the three low bits zero are inputs.
                    actual = Operator(Qfrht(num_targets, alpha)).data[:, ::8]
                    np.testing.assert_allclose(actual[::8], expected, atol=1e-12)
                    np.testing.assert_allclose(
                        actual.reshape(size, 8, size)[:, 1:], 0, atol=1e-12
                    )

    def test_append_and_bind(self):
        alpha = Parameter("alpha")
        circuit = QuantumCircuit(5)
        circuit.x(0)
        Qfrht.qfrht(circuit, alpha, controls=[2, 3, 4], targets=[0, 1])
        output = Statevector(circuit.assign_parameters({alpha: 1})).data
        expected = np.zeros(32)
        expected[:4] = _hartley(4)[:, 1]
        np.testing.assert_allclose(output, expected, atol=1e-12)

    def test_zero_targets(self):
        np.testing.assert_allclose(Operator(Qfrht(0, 0.5)).data, np.eye(8))
