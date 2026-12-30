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

"""Quantum fractional Hartley transform."""

from math import pi

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate

try:
    from qiskit.circuit.library import QFTGate as _fourier_gate
except ImportError:  # Qiskit versions before QFTGate was introduced.
    from qiskit.circuit.library import QFT

    def _fourier_gate(num_qubits):
        """Return the positive-exponent Fourier gate."""
        return QFT(num_qubits).to_gate()


class Qfrht(Gate):
    """Fractional power of the normalized discrete Hartley transform H.

    The first three qubits are ancillas initialized to |000> and restored
    to |000>. The remaining `num_targets` qubits hold the input signal.
    Order `alpha` applies (I + H)/2 + exp(i*pi*alpha) (I - H)/2.
    In particular, order one gives H and order two gives the identity.

    References:
        https://arxiv.org/abs/quant-ph/0111039, Section 5
        https://doi.org/10.3390/fractalfract7030269, Section 4
    """

    def __init__(self, num_targets, alpha):
        self.controls = QuantumRegister(3)
        self.targets = QuantumRegister(num_targets)
        super().__init__("qfrht", num_targets + 3, [alpha], "QFrHT")

    @property
    def alpha(self):
        """Return the transform order, including any parameter binding."""
        return self.params[0]

    def _define(self):
        circuit = QuantumCircuit(self.controls, self.targets)
        if self.targets:
            sign, low, high = self.controls

            # For Qiskit's Fourier transform F, H = ((1-i)F + (1+i)F^3)/2.
            # Phase estimation maps F eigenvalue i^k to k. The Hartley
            # eigenvalue is +1 for k = 0, 1 and -1 for k = 2, 3.
            estimate = QuantumCircuit(self.controls, self.targets)
            fourier = _fourier_gate(len(self.targets)).control()
            estimate.h([low, high])
            estimate.append(fourier, [low, *self.targets])
            estimate.append(fourier, [high, *self.targets])
            estimate.append(fourier, [high, *self.targets])
            estimate.append(_fourier_gate(2).inverse(), [low, high])
            estimate.cx(high, sign)

            circuit.compose(estimate, inplace=True)
            circuit.p(pi * self.alpha, sign)
            circuit.compose(estimate.inverse(), inplace=True)

        self.definition = circuit

    @staticmethod
    def qfrht(circuit, alpha, controls, targets):
        """Append the transform using three clean ancillas and the given targets."""
        circuit.append(Qfrht(len(targets), alpha), [*controls, *targets])
