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

"""
Tests for the frqi.py module.
"""

from unittest import TestCase
import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.quantum_info import Statevector
from qclib.state_preparation import FrqiInitialize


# pylint: disable=missing-function-docstring
# pylint: disable=missing-class-docstring

N_QUBITS = 7

class TestFrqi(TestCase):
    def test_simplify_auto(self):
        div = 2**4

        pattern_vector = np.random.rand(2**N_QUBITS//div)
        state_vector = pattern_vector.copy()
        for _ in range(1, div):
            state_vector = np.concatenate((state_vector, pattern_vector,))
        state_vector = state_vector / np.linalg.norm(state_vector)

        circuit1 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit1,
            state_vector,
            opt_params={'rescale':True, 'simplify': True}
        )
        circuit2 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit2,
            state_vector,
            opt_params={'rescale':True, 'simplify': False}
        )

        state1 = Statevector(circuit1).data
        state2 = Statevector(circuit2).data

        pm = generate_preset_pass_manager(
            basis_gates=['u', 'cx'],
            optimization_level=0
        )
        t_circuit1 = pm.run(circuit1.decompose())
        t_circuit2 = pm.run(circuit2.decompose())

        n_cx1 = t_circuit1.count_ops()['cx']
        n_cx2 = t_circuit2.count_ops()['cx']

        self.assertTrue(n_cx1 < n_cx2)
        self.assertTrue(np.allclose(state1, state2))

    def test_simplify_multiplexor(self):
        div = 2**4

        pattern_vector = np.random.rand(2**N_QUBITS//div)
        state_vector = pattern_vector.copy()
        for _ in range(1, div):
            state_vector = np.concatenate((state_vector, pattern_vector,))
        state_vector = state_vector / np.linalg.norm(state_vector)

        circuit1 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit1,
            state_vector,
            opt_params={'rescale':True, 'simplify': True, 'method': 'multiplexor'}
        )
        circuit2 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit2,
            state_vector,
            opt_params={'rescale':True, 'simplify': False, 'method': 'multiplexor'}
        )

        state1 = Statevector(circuit1).data
        state2 = Statevector(circuit2).data

        pm = generate_preset_pass_manager(
            basis_gates=['u', 'cx'],
            optimization_level=0
        )
        t_circuit1 = pm.run(circuit1.decompose())
        t_circuit2 = pm.run(circuit2.decompose())

        n_cx1 = t_circuit1.count_ops()['cx']
        n_cx2 = t_circuit2.count_ops()['cx']

        self.assertTrue(n_cx1 <= n_cx2)
        self.assertTrue(np.allclose(state1, state2))

    def test_simplify_mcg(self):
        div = 2**4

        pattern_vector = np.random.rand(2**N_QUBITS//div)
        state_vector = pattern_vector.copy()
        for _ in range(1, div):
            state_vector = np.concatenate((state_vector, pattern_vector,))
        state_vector = state_vector / np.linalg.norm(state_vector)

        circuit1 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit1,
            state_vector,
            opt_params={'rescale':True, 'simplify': True, 'method': 'mcg'}
        )
        circuit2 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit2,
            state_vector,
            opt_params={'rescale':True, 'simplify': False, 'method': 'mcg'}
        )

        state1 = Statevector(circuit1).data
        state2 = Statevector(circuit2).data

        pm = generate_preset_pass_manager(
            basis_gates=['u', 'cx'],
            optimization_level=0
        )
        t_circuit1 = pm.run(circuit1.decompose())
        t_circuit2 = pm.run(circuit2.decompose())

        n_cx1 = t_circuit1.count_ops()['cx']
        n_cx2 = t_circuit2.count_ops()['cx']

        self.assertTrue(n_cx1 <= n_cx2)
        self.assertTrue(np.allclose(state1, state2))

    def test_separability(self):
        div = 2**4

        pattern_vector = np.random.rand(2**N_QUBITS//div)
        state_vector = pattern_vector.copy()
        for _ in range(1, div):
            state_vector = np.concatenate((state_vector, pattern_vector,))
        state_vector = state_vector / np.linalg.norm(state_vector)

        circuit1 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit1,
            state_vector,
            opt_params={'rescale':True}
        )

        pm = generate_preset_pass_manager(
            basis_gates=['u', 'cx'],
            optimization_level=0
        )
        t_circuit1 = pm.run(circuit1.decompose())

        n_cx1 = t_circuit1.count_ops()['cx']

        self.assertTrue(n_cx1 == 2**N_QUBITS // div)

    def test_simplify_true(self):
        state_vector = np.random.rand(2**N_QUBITS)
        state_vector = state_vector / np.linalg.norm(state_vector)

        circuit1 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit1,
            state_vector,
            opt_params={'rescale':True, 'method': 'multiplexor', 'simplify': True}
        )

        circuit2 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit2,
            state_vector,
            opt_params={'rescale':True, 'method': 'mcg', 'simplify': True}
        )

        state1 = Statevector(circuit1).data
        state2 = Statevector(circuit2).data

        self.assertTrue(np.allclose(state1, state2))

    def test_simplify_false(self):
        state_vector = np.random.rand(2**N_QUBITS)
        state_vector = state_vector / np.linalg.norm(state_vector)

        circuit1 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit1,
            state_vector,
            opt_params={'rescale':True, 'method': 'multiplexor', 'simplify': False}
        )

        circuit2 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit2,
            state_vector,
            opt_params={'rescale':True, 'method': 'mcg', 'simplify': False}
        )

        state1 = Statevector(circuit1).data
        state2 = Statevector(circuit2).data

        self.assertTrue(np.allclose(state1, state2))

    def test_cnot_count_fixed(self):
        """
        See Figure 9 of the article:
        https://link.springer.com/article/10.1007/s11128-010-0177-y

        In it, theta_2 repeats three times, allowing for a further
        simplification, which consists of ignoring the multicontrolled
        operations of the angles that repeat, adding a Ry rotation of that
        angle, and subtracting it from the angles left with controls. With this
        simplification, only the multicontrolled operation theta_1 remains,
        with three controls, resulting in just ``n_cx2=8`` CNOTs
        (for ``'method': 'auto'``, which results in ``multiplexor``) and
        ``n_cx1=14`` (for ``'method': 'mcg'``).
        """

        state_vector = [0.0] * 2**N_QUBITS
        i = 0
        while i < 2**N_QUBITS:
            state_vector[i] = 1.0
            i = i + 2**(N_QUBITS//2)

        state_vector = state_vector / np.linalg.norm(state_vector)

        circuit1 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit1,
            state_vector,
            opt_params={'rescale':True, 'method': 'mcg'}
        )

        circuit2 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit2,
            state_vector,
            opt_params={'rescale':True, 'method': 'auto'}
        )

        state1 = Statevector(circuit1).data
        state2 = Statevector(circuit2).data

        pm = generate_preset_pass_manager(
            basis_gates=['u', 'cx'],
            optimization_level=0
        )
        t_circuit1 = pm.run(circuit1.decompose())
        t_circuit2 = pm.run(circuit2.decompose())

        n_cx1 = t_circuit1.count_ops()['cx']
        n_cx2 = t_circuit2.count_ops()['cx']

        self.assertTrue(n_cx1 > n_cx2)
        self.assertTrue(np.allclose(state1, state2))

    def test_cnot_count_random(self):
        state_vector = np.random.rand(2**N_QUBITS)
        state_vector = state_vector / np.linalg.norm(state_vector)

        circuit1 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit1,
            state_vector,
            opt_params={'rescale':True, 'method': 'multiplexor'}
        )

        circuit2 = QuantumCircuit(N_QUBITS+1)
        FrqiInitialize.initialize(
            circuit2,
            state_vector,
            opt_params={'rescale':True, 'method': 'auto'}
        )

        state1 = Statevector(circuit1).data
        state2 = Statevector(circuit2).data

        pm = generate_preset_pass_manager(
            basis_gates=['u', 'cx'],
            optimization_level=0
        )
        t_circuit1 = pm.run(circuit1.decompose())
        t_circuit2 = pm.run(circuit2.decompose())

        n_cx1 = t_circuit1.count_ops()['cx']
        n_cx2 = t_circuit2.count_ops()['cx']

        self.assertTrue(n_cx1 >= n_cx2)
        self.assertTrue(np.allclose(state1, state2))

    def test_invalid_angles(self):
        for params in ([-10.0, 1.0], [1.0, 99.0], [0.0, np.nan]):
            with self.assertRaises(ValueError):
                FrqiInitialize(params)

        FrqiInitialize([0.0, np.pi])

    def test_rescale_float32(self):
        pixels = np.array([0, 255], dtype=np.float32)
        gate = FrqiInitialize(pixels, opt_params={"rescale": True})
        expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
        np.testing.assert_allclose(
            Statevector(gate.definition).data, expected, atol=1e-12
        )

    def test_float32_angles_without_rescaling(self):
        angles = np.array([np.pi / 2, np.pi], dtype=np.float32)
        gate = FrqiInitialize(angles)
        expected = np.array([0.5, 0, 0.5, 1 / np.sqrt(2)])
        np.testing.assert_allclose(
            Statevector(gate.definition).data, expected, atol=1e-7
        )

        above_pi = np.nextafter(angles[-1], np.float32(np.inf))
        with self.assertRaises(ValueError):
            FrqiInitialize([0.0, above_pi])
        with self.assertRaises(ValueError):
            FrqiInitialize([0.0, np.nextafter(np.pi, np.inf)])
