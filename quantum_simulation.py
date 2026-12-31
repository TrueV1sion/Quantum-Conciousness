# quantum_simulation.py

from qiskit import QuantumCircuit, Aer, execute
from qiskit.quantum_info import DensityMatrix, Statevector, concurrence, partial_trace
from qiskit.extensions import UnitaryGate
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import logging

class QuantumSimulator:
    """
    Simulate quantum circuits and states using Qiskit.
    Provides integration between quantum simulations and the main system.
    """
    
    def __init__(self, num_qubits: int):
        """
        Initialize quantum simulator.
        
        Args:
            num_qubits: Number of qubits to simulate
        """
        if type(num_qubits) is not int or num_qubits < 1:
            raise ValueError("Expected a positive integer number of qubits")
        self.num_qubits = num_qubits
        self.logger = logging.getLogger(__name__)
        self.backend = Aer.get_backend('statevector_simulator')
        self.current_state = None
        self.logger.info(f"Quantum Simulator initialized with {num_qubits} qubits")
    
    def create_circuit(self, operations: List[Dict[str, Any]] = None) -> QuantumCircuit:
        """
        Create a quantum circuit with specified operations.
        
        Args:
            operations: List of operations to apply, each specified as a dictionary
                       with 'type' and 'params' keys
            
        Returns:
            QuantumCircuit instance
        """
        try:
            circuit = QuantumCircuit(self.num_qubits)
            
            if operations:
                for op in operations:
                    self._apply_operation(circuit, op)
            else:
                # Default: Create superposition state
                for qubit in range(self.num_qubits):
                    circuit.h(qubit)
            
            return circuit
            
        except Exception as e:
            self.logger.error(f"Circuit creation failed: {str(e)}")
            raise
    
    def simulate_circuit(self, circuit: QuantumCircuit) -> Statevector:
        """
        Simulate quantum circuit and return statevector.
        
        Args:
            circuit: QuantumCircuit to simulate
            
        Returns:
            Resulting Statevector
        """
        try:
            if circuit.num_qubits != self.num_qubits:
                raise ValueError("Circuit width does not match this simulator")
            job = execute(circuit, self.backend)
            result = job.result()
            statevector = result.get_statevector(circuit)
            self.current_state = Statevector(statevector)
            return self.current_state
            
        except Exception as e:
            self.logger.error(f"Circuit simulation failed: {str(e)}")
            raise
    
    def get_density_matrix(self) -> np.ndarray:
        """
        Get density matrix of current state.
        
        Returns:
            Density matrix as numpy array
        """
        if self.current_state is None:
            raise ValueError("No current state available. Run simulation first.")
        
        try:
            density_matrix = DensityMatrix(self.current_state)
            return density_matrix.data
            
        except Exception as e:
            self.logger.error(f"Density matrix calculation failed: {str(e)}")
            raise
    
    def get_entanglement_map(self) -> Dict[str, float]:
        """
        Calculate two-qubit concurrence, including for mixed reduced pairs.
        
        Returns:
            Dictionary mapping qubit pairs to concurrence in [0, 1].
        """
        if self.current_state is None:
            raise ValueError("No current state available. Run simulation first.")
        
        try:
            density_matrix = self.get_density_matrix()
            entanglement_map = {}
            
            # Calculate pairwise entanglement
            for i in range(self.num_qubits):
                for j in range(i + 1, self.num_qubits):
                    entanglement = self._calculate_entanglement(density_matrix, i, j)
                    entanglement_map[f"q{i}-q{j}"] = float(entanglement)
            
            return entanglement_map
            
        except Exception as e:
            self.logger.error(f"Entanglement mapping failed: {str(e)}")
            raise
    
    def state_to_tensor(self) -> torch.Tensor:
        """Export independent float32 [real, imaginary] rows per basis state.

        The old magnitude-only vector lost phase. Use torch.linalg.vector_norm
        on the final axis of the exported tensor for a magnitude-only display.
        """
        if self.current_state is None:
            raise ValueError("No current state available. Run simulation first.")
        amplitudes = torch.from_numpy(self.current_state.data)
        return torch.view_as_real(amplitudes).to(dtype=torch.float32, copy=True)

    def tensor_to_state(self, tensor: torch.Tensor) -> None:
        """Import amplitude pairs or a real/complex vector and normalize.

        This is a snapshot boundary. Gradients and device placement are not
        retained. Legacy magnitudes imply zero phase, which cannot restore
        relative phases discarded by an older export.
        """
        count = 1 << self.num_qubits
        if tensor.shape == (count,):
            vector = tensor.detach().to(device="cpu", dtype=torch.complex128)
            pairs = torch.view_as_real(vector.resolve_conj())
        elif tensor.shape == (count, 2) and not tensor.is_complex():
            pairs = tensor.detach().to(device="cpu", dtype=torch.float64)
        else:
            raise ValueError(f"Expected {count} amplitudes or {count} real/imaginary pairs")
        if not torch.isfinite(pairs).all():
            raise ValueError("Amplitudes must be finite")
        scale = pairs.abs().max()
        if scale == 0:
            raise ValueError("Cannot normalize a zero state")
        # Rescale real coordinates first to avoid overflow and underflow.
        scaled = pairs / scale
        normalized = scaled / torch.linalg.vector_norm(scaled)
        vector = torch.complex(normalized[:, 0], normalized[:, 1])
        self.current_state = Statevector(vector.numpy())

    def get_quantum_features(self) -> Dict[str, Any]:
        """
        Extract quantum features from current state.
        
        Returns:
            Dictionary of quantum features
        """
        if self.current_state is None:
            raise ValueError("No current state available. Run simulation first.")
        
        try:
            features = {
                'entanglement_map': self.get_entanglement_map(),
                'state_purity': self._calculate_purity(),
                'state_entropy': self._calculate_entropy(),
                'superposition_measure': self._calculate_superposition(),
                'phase_distribution': self._calculate_phase_distribution()
            }
            return features
            
        except Exception as e:
            self.logger.error(f"Feature extraction failed: {str(e)}")
            raise
    
    def _apply_operation(self, circuit: QuantumCircuit, operation: Dict[str, Any]) -> None:
        """Apply quantum operation to circuit."""
        op_type = operation['type']
        params = operation.get('params', {})
        
        if op_type == 'hadamard':
            circuit.h(params['qubit'])
        elif op_type == 'cnot':
            circuit.cx(params['control'], params['target'])
        elif op_type == 'phase':
            circuit.p(params['phi'], params['qubit'])
        elif op_type == 'custom_unitary':
            unitary = UnitaryGate(params['matrix'])
            circuit.append(unitary, [params['qubit']])
        else:
            raise ValueError(f"Unknown operation {op_type!r}")
    
    def _calculate_entanglement(self, density_matrix: np.ndarray, qubit1: int, qubit2: int) -> float:
        """Concurrence of the selected reduced pair, not its mixedness."""
        if qubit1 == qubit2:
            raise ValueError("A pair requires two distinct qubits")
        reduced = self._partial_trace(density_matrix, [qubit1, qubit2])
        return float(concurrence(DensityMatrix(reduced)))

    def _partial_trace(self, density_matrix: np.ndarray, qubits: List[int]) -> np.ndarray:
        """Keep the given subset in Qiskit order (lowest index least significant)."""
        if not qubits or len(set(qubits)) != len(qubits) or any(
            q not in range(self.num_qubits) for q in qubits
        ):
            raise ValueError("Expected distinct qubit indices in range")
        state = DensityMatrix(density_matrix)
        if state.num_qubits != self.num_qubits:
            raise ValueError("Density matrix width does not match this simulator")
        discard = [q for q in range(self.num_qubits) if q not in qubits]
        return partial_trace(state, discard).data if discard else state.data.copy()

    def _calculate_purity(self) -> float:
        """Calculate state purity."""
        density_matrix = self.get_density_matrix()
        return float(np.real(np.trace(np.matmul(density_matrix, density_matrix))))
    
    def _calculate_entropy(self) -> float:
        """Calculate von Neumann entropy."""
        density_matrix = self.get_density_matrix()
        eigenvalues = np.linalg.eigvalsh(density_matrix)
        # Remove small imaginary components and zero eigenvalues
        eigenvalues = np.real(eigenvalues[eigenvalues > 1e-10])
        return max(0.0, float(-np.sum(eigenvalues * np.log2(eigenvalues))))
    
    def _calculate_superposition(self) -> float:
        """Calculate degree of superposition."""
        if self.current_state is None:
            return 0.0
        state_vector = self.current_state.data
        # Use normalized L1 norm as superposition measure
        return min(1.0, float(np.sum(np.abs(state_vector)) / np.sqrt(len(state_vector))))
    
    def _calculate_phase_distribution(self) -> Dict[str, Optional[float]]:
        """Calculate phase distribution of state."""
        if self.current_state is None:
            return {}
        state_vector = self.current_state.data
        # Fix global phase by the largest component, ignoring zero amplitudes.
        # Entropy here describes a 16-bin, probability-weighted phase histogram.
        ref = state_vector[np.argmax(np.abs(state_vector))]
        weights = np.abs(state_vector) ** 2
        mask = weights > 0
        phases = np.mod(np.angle(state_vector[mask] * ref.conjugate()), 2 * np.pi)
        probs = weights[mask] / weights[mask].sum()
        bins = np.histogram(phases, bins=16, range=(0, 2 * np.pi), weights=probs)[0]
        bins = bins[bins > 0]
        mean = np.sum(probs * np.exp(1j * phases))
        return {
            'mean_phase': float(np.angle(mean)) if abs(mean) > 1e-12 else None,
            'phase_std': float(np.sqrt(-2 * np.log(min(1.0, abs(mean))))) if abs(mean) > 1e-12 else None,
            'phase_entropy': max(0.0, float(-np.sum(bins * np.log2(bins))))
        }
