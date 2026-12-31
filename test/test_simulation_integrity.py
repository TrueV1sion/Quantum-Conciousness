"""Regression checks for the Qiskit 0.45.3 / Aer 0.13.3 CPU simulator."""
import numpy as np
import pytest
import torch
from qiskit import QuantumCircuit
from qiskit.quantum_info import state_fidelity

from quantum_processor import QuantumProcessor
from quantum_simulation import QuantumSimulator


def test_quick_start_processor_constructs_a_circuit():
    assert QuantumProcessor(2).create_quantum_circuit().num_qubits == 2


@pytest.mark.parametrize("phase", [0, np.pi, np.pi / 2])
def test_bell_phase_survives_aer_roundtrip(phase):
    sim = QuantumSimulator(2)
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.p(phase, 1)
    source = sim.simulate_circuit(circuit)
    packet = sim.state_to_tensor()
    assert packet.shape == (4, 2) and packet.dtype == torch.float32
    sim.tensor_to_state(packet)
    assert state_fidelity(source, sim.current_state) > 1 - 1e-12
    assert sim.get_entanglement_map()["q0-q1"] == pytest.approx(1, abs=1e-7)
    packet.zero_()
    assert state_fidelity(source, sim.current_state) > 1 - 1e-12


@pytest.mark.parametrize("n", [2, 4, 8])
def test_random_complex_roundtrips(n):
    sim = QuantumSimulator(n)
    rng = np.random.default_rng(1231)
    for _ in range(256):
        vector = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        sim.tensor_to_state(torch.tensor(vector, requires_grad=True))
        source = sim.current_state
        np.testing.assert_allclose(source.data, vector / np.linalg.norm(vector))
        sim.tensor_to_state(sim.state_to_tensor())
        assert state_fidelity(source, sim.current_state) > 1 - 1e-12


def test_trace_keeps_nonadjacent_indices_in_qiskit_order():
    sim = QuantumSimulator(3)
    # q2 is in |+>, q0 is in |0>. In q2 q0 order, indices 0 and 2 survive.
    vector = torch.zeros(8)
    vector[[0, 4]] = 1
    sim.tensor_to_state(vector)
    reduced = sim._partial_trace(sim.get_density_matrix(), [0, 2])
    expected = np.array([1, 0, 1, 0])
    np.testing.assert_allclose(reduced, np.outer(expected, expected) / 2)
    assert np.trace(reduced) == pytest.approx(1)


def test_nonadjacent_bell_and_mixed_separable_pairs():
    sim = QuantumSimulator(3)
    vector = torch.zeros(8)
    vector[[0, 5]] = 1
    sim.tensor_to_state(vector)
    assert sim.get_entanglement_map() == pytest.approx(
        {"q0-q1": 0, "q0-q2": 1, "q1-q2": 0}, abs=1e-7
    )
    # Every two-qubit marginal of this GHZ state is mixed and separable.
    vector.zero_()
    vector[[0, 7]] = 1
    sim.tensor_to_state(vector)
    assert max(sim.get_entanglement_map().values()) < 1e-7


def test_product_and_snapshot_independence():
    sim = QuantumSimulator(2)
    sim.tensor_to_state(torch.ones(4))
    packet = sim.state_to_tensor()
    packet.zero_()
    assert sim.get_entanglement_map()["q0-q1"] < 1e-7
    np.testing.assert_allclose(sim.current_state.data, 0.5)


def test_bad_input_leaves_last_good_snapshot_unchanged():
    sim = QuantumSimulator(2)
    sim.tensor_to_state(torch.ones(4))
    original = sim.current_state
    for value in (torch.zeros(4), torch.ones(8), torch.ones(2, 2),
                  torch.ones(4, 2, dtype=torch.complex64),
                  torch.full((4,), torch.nan), torch.full((4, 2), torch.inf)):
        with pytest.raises(ValueError):
            sim.tensor_to_state(value)
    with pytest.raises(ValueError):
        sim.simulate_circuit(QuantumCircuit(3))
    assert sim.current_state is original
