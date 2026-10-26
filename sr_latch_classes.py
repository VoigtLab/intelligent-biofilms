"""
sr_latch_classes.py

Standalone module for SR latch simulation using genetic NOR gates.

Contains:
    Gate              - transfer-function container (Hill equation, repressing and activating)
    SR_Latch          - two cross-coupled NOR gates (Q, Qbar)
    SR_Latch_output   - same latch with an additional activating output gate on Qbar

Usage
-----
    from sr_latch_classes import Gate, SR_Latch, SR_Latch_output

    # Gate(ymax, ymin, kd, n, name=...)
    gate1   = Gate(ymax1, ymin1, kd1, n1, name='gate1')   # NOR gate producing Q
    gate2   = Gate(ymax2, ymin2, kd2, n2, name='gate2')   # NOR gate producing Qbar
    out1    = Gate(ymax3, ymin3, kd3, n3, name='out1')    # reporter driven by Qbar

    in1 = [low, high]   # Set input levels
    in2 = [low, high]   # Reset input levels

    # Latch alone
    latch = SR_Latch(gate1, gate2, in1, in2)
    results = latch.get_truth_table()
    latch.print_circuit_score(results)

    # Latch plus reporter output
    latch_out = SR_Latch_output(gate1, gate2, in1, in2, out1)
    results = latch_out.get_truth_table()
    latch_out.print_circuit_score(results)
"""

import numpy as np
import pandas as pd
import random
import copy
from pprint import pprint


class Gate:
    def __init__(self, ymax, ymin, kd, n, name=None):
        self.ymax = ymax
        self.ymin = ymin
        self.kd = kd
        self.n = n
        self.name = name

    def hill_eqn(self, x):
        """Repressing (inverted) response: high input -> low output."""
        return self.ymin + ((self.ymax - self.ymin) * self.kd**self.n)/(x**self.n + self.kd**self.n)

    def hill_eqn_positive(self, x):
        """Activating response: high input -> high output."""
        return self.ymin + ((self.ymax - self.ymin) * x**self.n)/(x**self.n + self.kd**self.n)

    def inverse_hill(self, x):
        """Calculate inverse Hill function for repressor"""
        y = np.asarray(x)
        y_clipped = np.clip(y, self.ymin + 1e-10, self.ymax - 1e-10)
        ratio = (y_clipped - self.ymin) / (self.ymax - y_clipped)
        return self.kd * (ratio ** (1.0 / self.n))

    def get_repressor(self):
        return self.name.split('_')[1]

    def __eq__(self, other):
        if not isinstance(other, Gate):
            # don't attempt to compare against unrelated types
            return NotImplemented
        return self.name == other.name

    def __str__(self):
        return str(self.name)


class SR_Latch:
    def __init__(self, nor_gate1, nor_gate2, S_input, R_input, initial_Q=None, initial_Qbar=None):
        """
        SR Latch using two NOR gates

        Args:
            nor_gate1: Gate object for the first NOR gate (produces Q output)
            nor_gate2: Gate object for the second NOR gate (produces Qbar output)
            S_input: Set input levels [low, high]
            R_input: Reset input levels [low, high]
            initial_Q: Initial Q state (if None, defaults to ymin)
            initial_Qbar: Initial Qbar state (if None, defaults to ymin)
        """
        self.nor_gate1 = nor_gate1  # NOR gate that produces Q
        self.nor_gate2 = nor_gate2  # NOR gate that produces Qbar
        self.S_input = S_input
        self.R_input = R_input

        # Set initial conditions
        self.initial_Q = initial_Q if initial_Q is not None else nor_gate1.ymin
        self.initial_Qbar = initial_Qbar if initial_Qbar is not None else nor_gate2.ymin

        self.used_gates = [nor_gate1, nor_gate2]
        self.used_gate_names = [g.name for g in self.used_gates]

    def simulate_single_state(self, S_val, R_val, max_iterations=1000, tolerance=1e-6, verbose=False):
        """
        Simulate a single SR latch state until convergence

        Args:
            S_val: Set input value
            R_val: Reset input value
            max_iterations: Maximum number of iterations
            tolerance: Convergence tolerance
            verbose: Print convergence information

        Returns:
            tuple: (final_Q, final_Qbar, converged, iterations, trace)
        """
        # Initialize states
        Q = self.initial_Q
        Qbar = self.initial_Qbar

        trace = []
        converged = False

        for iteration in range(max_iterations):
            prev_Q = Q
            prev_Qbar = Qbar

            # NOR gate 1: Q = NOR(S, Qbar)
            # Input to NOR gate 1 is S + Qbar
            nor1_input = S_val + Qbar
            Q = self.nor_gate1.hill_eqn(nor1_input)

            # NOR gate 2: Qbar = NOR(R, Q)
            # Input to NOR gate 2 is R + previous Q (for numerical stability)
            nor2_input = R_val + prev_Q
            Qbar = self.nor_gate2.hill_eqn(nor2_input)

            # Store trace
            trace.append({
                'iteration': iteration + 1,
                'Q': Q,
                'Qbar': Qbar,
                'nor1_input': nor1_input,
                'nor2_input': nor2_input,
                'error': abs(Q - prev_Q) + abs(Qbar - prev_Qbar)
            })

            # Check convergence
            error = abs(Q - prev_Q) + abs(Qbar - prev_Qbar)
            if error < tolerance:
                converged = True
                if verbose:
                    print(f"Converged after {iteration + 1} iterations with error {error:.2e}")
                break

        if not converged and verbose:
            print(f"Did not converge after {max_iterations} iterations. Final error: {error:.2e}")

        return Q, Qbar, converged, iteration + 1, trace

    def simulate(self, max_iterations=1000, tolerance=1e-6, verbose=False):
        """
        Simulate all four possible input combinations for SR latch

        Returns:
            dict: Results for all input combinations
        """
        input_combinations = [
            (self.S_input[0], self.R_input[0]),  # S=0, R=0 (Hold)
            (self.S_input[1], self.R_input[0]),  # S=1, R=0 (Set)
            (self.S_input[0], self.R_input[1]),  # S=0, R=1 (Reset)
            (self.S_input[1], self.R_input[1])   # S=1, R=1 (Invalid/Race)
        ]

        state_names = ['Hold (S=0,R=0)', 'Set (S=1,R=0)', 'Reset (S=0,R=1)', 'Invalid (S=1,R=1)']

        results = {}

        for i, (S_val, R_val) in enumerate(input_combinations):
            if verbose:
                print(f"\n--- Simulating {state_names[i]} ---")

            Q, Qbar, converged, iterations, trace = self.simulate_single_state(
                S_val, R_val, max_iterations, tolerance, verbose
            )

            results[state_names[i]] = {
                'inputs': (S_val, R_val),
                'outputs': (Q, Qbar),
                'converged': converged,
                'iterations': iterations,
                'trace': trace,
                'state_type': self._classify_state(Q, Qbar)
            }

            if verbose:
                print(f"Final outputs: Q={Q:.4f}, Qbar={Qbar:.4f}")
                print(f"State: {results[state_names[i]]['state_type']}")

        return results

    def _classify_state(self, Q, Qbar, threshold_factor=0.5):
        """
        Classify the latch state based on Q and Qbar values
        """
        Q_threshold = self.nor_gate1.ymin + threshold_factor * (self.nor_gate1.ymax - self.nor_gate1.ymin)
        Qbar_threshold = self.nor_gate2.ymin + threshold_factor * (self.nor_gate2.ymax - self.nor_gate2.ymin)

        Q_high = Q > Q_threshold
        Qbar_high = Qbar > Qbar_threshold

        if Q_high and not Qbar_high:
            return "SET (Q=1, Qbar=0)"
        elif not Q_high and Qbar_high:
            return "RESET (Q=0, Qbar=1)"
        elif not Q_high and not Qbar_high:
            return "BOTH LOW (Invalid)"
        else:
            return "BOTH HIGH (Race/Metastable)"

    def get_truth_table(self):
        """
        Generate truth table for the SR latch
        """
        results = self.simulate(verbose=False)

        print("SR Latch Truth Table:")
        print("=" * 70)
        print(f"{'State':<20} {'S':<5} {'R':<5} {'Q':<10} {'Qbar':<10} {'Classification':<20}")
        print("-" * 70)

        for state_name, result in results.items():
            S_val, R_val = result['inputs']
            Q, Qbar = result['outputs']
            classification = result['state_type']
            print(f"{state_name:<20} {S_val:<5.1f} {R_val:<5.1f} {Q:<10.4f} {Qbar:<10.4f} {classification:<20}")

        return results

    def get_circuit_score(self, results=None, scoring_method='min_ratio'):
        """
        Calculate circuit score based on ON/OFF ratio for both Q and Qbar outputs

        Args:
            results: Simulation results (if None, will run simulation)
            scoring_method: 'min_ratio', 'geometric_mean', or 'harmonic_mean'

        Returns:
            dict: Detailed scoring information
        """
        if results is None:
            results = self.simulate(verbose=False)

        # Only the two latching states are scored. Hold (S=0,R=0) keeps the
        # previous state and Invalid (S=1,R=1) is undefined, so both are excluded.
        #
        # With this wiring (Q = NOR(S, Qbar), Qbar = NOR(R, Q)), each input
        # represses the gate it feeds, so:
        #   Set   (S=1,R=0) -> Q LOW,  Qbar HIGH
        #   Reset (S=0,R=1) -> Q HIGH, Qbar LOW

        # Extract outputs
        set_Q = results['Set (S=1,R=0)']['outputs'][0]      # Q LOW
        set_Qbar = results['Set (S=1,R=0)']['outputs'][1]   # Qbar HIGH

        reset_Q = results['Reset (S=0,R=1)']['outputs'][0]    # Q HIGH
        reset_Qbar = results['Reset (S=0,R=1)']['outputs'][1] # Qbar LOW

        # Q dynamic range: ON in the Reset state, OFF in the Set state
        Q_on = reset_Q
        Q_off = set_Q
        Q_score = Q_on / Q_off if Q_off > 0 else float('inf')

        # Qbar dynamic range: ON in the Set state, OFF in the Reset state
        Qbar_on = set_Qbar
        Qbar_off = reset_Qbar
        Qbar_score = Qbar_on / Qbar_off if Qbar_off > 0 else float('inf')

        # Calculate overall circuit score
        if scoring_method == 'min_ratio':
            circuit_score = min(Q_score, Qbar_score)
        elif scoring_method == 'geometric_mean':
            circuit_score = np.sqrt(Q_score * Qbar_score)
        elif scoring_method == 'harmonic_mean':
            circuit_score = 2 * Q_score * Qbar_score / (Q_score + Qbar_score)
        else:
            raise ValueError(f"Unknown scoring method: {scoring_method}")

        # Additional metrics
        Q_separation = Q_on - Q_off
        Qbar_separation = Qbar_on - Qbar_off

        score_info = {
            'circuit_score': circuit_score,
            'Q_score': Q_score,
            'Qbar_score': Qbar_score,
            'Q_on': Q_on,
            'Q_off': Q_off,
            'Q_separation': Q_separation,
            'Qbar_on': Qbar_on,
            'Qbar_off': Qbar_off,
            'Qbar_separation': Qbar_separation,
            'scoring_method': scoring_method
        }

        return score_info

    def print_circuit_score(self, results=None, scoring_method='min_ratio'):
        """
        Print detailed circuit scoring information
        """
        score_info = self.get_circuit_score(results, scoring_method)

        print(f"\nSR Latch Circuit Score (Method: {scoring_method})")
        print("=" * 60)
        print(f"Overall Circuit Score: {score_info['circuit_score']:.4f}")
        print()
        print("Individual Output Scores:")
        print(f"  Q Score (Q_on/Q_off):       {score_info['Q_score']:.4f}")
        print(f"  Qbar Score (Qbar_on/Qbar_off): {score_info['Qbar_score']:.4f}")
        print()
        print("Output Values:")
        print(f"  Q when ON (Set):    {score_info['Q_on']:.4f}")
        print(f"  Q when OFF (Reset): {score_info['Q_off']:.4f}")
        print(f"  Q Separation:       {score_info['Q_separation']:.4f}")
        print()
        print(f"  Qbar when ON (Reset): {score_info['Qbar_on']:.4f}")
        print(f"  Qbar when OFF (Set):  {score_info['Qbar_off']:.4f}")
        print(f"  Qbar Separation:      {score_info['Qbar_separation']:.4f}")
        print()

        # Performance interpretation
        if score_info['circuit_score'] > 10:
            performance = "Excellent"
        elif score_info['circuit_score'] > 5:
            performance = "Good"
        elif score_info['circuit_score'] > 2:
            performance = "Fair"
        else:
            performance = "Poor"

        print(f"Performance Rating: {performance}")

        return score_info

    def plot_convergence(self, state_name, results=None):
        """
        Plot convergence trace for a specific state
        """
        if results is None:
            results = self.simulate(verbose=False)

        if state_name not in results:
            print(f"State '{state_name}' not found in results")
            return

        trace = results[state_name]['trace']
        iterations = [t['iteration'] for t in trace]
        Q_vals = [t['Q'] for t in trace]
        Qbar_vals = [t['Qbar'] for t in trace]
        errors = [t['error'] for t in trace]

        try:
            import matplotlib.pyplot as plt

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

            # Plot Q and Qbar convergence
            ax1.plot(iterations, Q_vals, 'b-', label='Q', linewidth=2)
            ax1.plot(iterations, Qbar_vals, 'r-', label='Qbar', linewidth=2)
            ax1.set_xlabel('Iteration')
            ax1.set_ylabel('Output Value')
            ax1.set_title(f'SR Latch Convergence - {state_name}')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # Plot error convergence
            ax2.semilogy(iterations, errors, 'g-', linewidth=2)
            ax2.set_xlabel('Iteration')
            ax2.set_ylabel('Error (log scale)')
            ax2.set_title('Convergence Error')
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()

        except ImportError:
            print("Matplotlib not available. Cannot plot convergence trace.")
            print(f"Final 5 iterations for {state_name}:")
            for t in trace[-5:]:
                print(f"  Iter {t['iteration']:3d}: Q={t['Q']:.6f}, Qbar={t['Qbar']:.6f}, Error={t['error']:.2e}")

    def __str__(self):
        return str([g.name for g in self.used_gates])


class SR_Latch_output:
    def __init__(self, nor_gate1, nor_gate2, S_input, R_input, output, initial_Q=None, initial_Qbar=None):
        """
        SR Latch using two NOR gates, with an activating output gate driven by Qbar

        Args:
            nor_gate1: Gate object for the first NOR gate (produces Q output)
            nor_gate2: Gate object for the second NOR gate (produces Qbar output)
            S_input: Set input levels [low, high]
            R_input: Reset input levels [low, high]
            output: Gate object for the reporter/output gate (activated by Qbar)
            initial_Q: Initial Q state (if None, defaults to ymin)
            initial_Qbar: Initial Qbar state (if None, defaults to ymin)
        """
        self.nor_gate1 = nor_gate1  # NOR gate that produces Q
        self.nor_gate2 = nor_gate2  # NOR gate that produces Qbar
        self.S_input = S_input
        self.R_input = R_input
        self.output = output

        # Set initial conditions
        self.initial_Q = initial_Q if initial_Q is not None else nor_gate1.ymin
        self.initial_Qbar = initial_Qbar if initial_Qbar is not None else nor_gate2.ymin

        self.used_gates = [nor_gate1, nor_gate2]
        self.used_gate_names = [g.name for g in self.used_gates]

    def simulate_single_state(self, S_val, R_val, max_iterations=1000, tolerance=1e-6, verbose=False):
        """
        Simulate a single SR latch state until convergence

        Args:
            S_val: Set input value
            R_val: Reset input value
            max_iterations: Maximum number of iterations
            tolerance: Convergence tolerance
            verbose: Print convergence information

        Returns:
            tuple: (final_Q, final_Qbar, Qbar_output, converged, iterations, trace)
        """
        # Initialize states
        Q = self.initial_Q
        Qbar = self.initial_Qbar
        Qbar_output = self.output.hill_eqn_positive(Qbar)

        trace = []
        converged = False

        for iteration in range(max_iterations):
            prev_Q = Q
            prev_Qbar = Qbar

            # NOR gate 1: Q = NOR(S, Qbar)
            # Input to NOR gate 1 is S + Qbar
            nor1_input = S_val + Qbar
            Q = self.nor_gate1.hill_eqn(nor1_input)

            # NOR gate 2: Qbar = NOR(R, Q)
            # Input to NOR gate 2 is R + previous Q (for numerical stability)
            nor2_input = R_val + prev_Q
            Qbar = self.nor_gate2.hill_eqn(nor2_input)

            # Store trace
            trace.append({
                'iteration': iteration + 1,
                'Q': Q,
                'Qbar': Qbar,
                'nor1_input': nor1_input,
                'nor2_input': nor2_input,
                'error': abs(Q - prev_Q) + abs(Qbar - prev_Qbar)
            })

            Qbar_output = self.output.hill_eqn_positive(Qbar)

            # Check convergence
            error = abs(Q - prev_Q) + abs(Qbar - prev_Qbar)
            if error < tolerance:
                converged = True
                Qbar_output = self.output.hill_eqn_positive(Qbar)
                if verbose:
                    print(f"Converged after {iteration + 1} iterations with error {error:.2e}")
                break

        if not converged and verbose:
            print(f"Did not converge after {max_iterations} iterations. Final error: {error:.2e}")

        return Q, Qbar, Qbar_output, converged, iteration + 1, trace

    def simulate(self, max_iterations=1000, tolerance=1e-6, verbose=False):
        """
        Simulate all four possible input combinations for SR latch

        Returns:
            dict: Results for all input combinations
        """
        input_combinations = [
            (self.S_input[0], self.R_input[0]),  # S=0, R=0 (Hold)
            (self.S_input[1], self.R_input[0]),  # S=1, R=0 (Set)
            (self.S_input[0], self.R_input[1]),  # S=0, R=1 (Reset)
            (self.S_input[1], self.R_input[1])   # S=1, R=1 (Invalid/Race)
        ]

        state_names = ['Hold (S=0,R=0)', 'Set (S=1,R=0)', 'Reset (S=0,R=1)', 'Invalid (S=1,R=1)']

        results = {}

        for i, (S_val, R_val) in enumerate(input_combinations):
            if verbose:
                print(f"\n--- Simulating {state_names[i]} ---")

            Q, Qbar, Qbar_out, converged, iterations, trace = self.simulate_single_state(
                S_val, R_val, max_iterations, tolerance, verbose
            )

            results[state_names[i]] = {
                'inputs': (S_val, R_val),
                'outputs': (Q, Qbar, Qbar_out),
                'converged': converged,
                'iterations': iterations,
                'trace': trace,
                'state_type': self._classify_state(Q, Qbar)
            }

            if verbose:
                print(f"Final outputs: Q={Q:.4f}, Qbar={Qbar:.4f}, Qbar_out={Qbar_out:.4f}")
                print(f"State: {results[state_names[i]]['state_type']}")

        return results

    def _classify_state(self, Q, Qbar, threshold_factor=0.5):
        """
        Classify the latch state based on Q and Qbar values
        """
        Q_threshold = self.nor_gate1.ymin + threshold_factor * (self.nor_gate1.ymax - self.nor_gate1.ymin)
        Qbar_threshold = self.nor_gate2.ymin + threshold_factor * (self.nor_gate2.ymax - self.nor_gate2.ymin)

        Q_high = Q > Q_threshold
        Qbar_high = Qbar > Qbar_threshold

        if Q_high and not Qbar_high:
            return "SET (Q=1, Qbar=0)"
        elif not Q_high and Qbar_high:
            return "RESET (Q=0, Qbar=1)"
        elif not Q_high and not Qbar_high:
            return "BOTH LOW (Invalid)"
        else:
            return "BOTH HIGH (Race/Metastable)"

    def get_truth_table(self):
        """
        Generate truth table for the SR latch
        """
        results = self.simulate(verbose=False)

        print("SR Latch Truth Table:")
        print("=" * 85)
        print(f"{'State':<20} {'S':<5} {'R':<5} {'Q':<10} {'Qbar':<10} {'Qbar_out':<10} {'Classification':<20}")
        print("-" * 85)

        for state_name, result in results.items():
            S_val, R_val = result['inputs']
            Q, Qbar, Qbar_out = result['outputs']
            classification = result['state_type']
            print(f"{state_name:<20} {S_val:<5.1f} {R_val:<5.1f} {Q:<10.4f} {Qbar:<10.4f} {Qbar_out:<10.4f} {classification:<20}")

        return results

    def get_circuit_score(self, results=None, scoring_method='min_ratio'):
        """
        Calculate circuit score based on ON/OFF ratio for the Q output and the
        reporter output driven by Qbar

        Args:
            results: Simulation results (if None, will run simulation)
            scoring_method: 'min_ratio', 'geometric_mean', or 'harmonic_mean'

        Returns:
            dict: Detailed scoring information
        """
        if results is None:
            results = self.simulate(verbose=False)

        # Only the two latching states are scored. Hold (S=0,R=0) keeps the
        # previous state and Invalid (S=1,R=1) is undefined, so both are excluded.
        #
        # With this wiring (Q = NOR(S, Qbar), Qbar = NOR(R, Q)), each input
        # represses the gate it feeds, so:
        #   Set   (S=1,R=0) -> Q LOW,  Qbar HIGH
        #   Reset (S=0,R=1) -> Q HIGH, Qbar LOW

        # Extract outputs (index 2 is the reporter output, not raw Qbar)
        set_Q = results['Set (S=1,R=0)']['outputs'][0]      # Q LOW
        set_Qbar = results['Set (S=1,R=0)']['outputs'][2]   # reporter HIGH

        reset_Q = results['Reset (S=0,R=1)']['outputs'][0]    # Q HIGH
        reset_Qbar = results['Reset (S=0,R=1)']['outputs'][2] # reporter LOW

        # Q dynamic range: ON in the Reset state, OFF in the Set state
        Q_on = reset_Q
        Q_off = set_Q
        Q_score = Q_on / Q_off if Q_off > 0 else float('inf')

        # Reporter dynamic range: ON in the Set state, OFF in the Reset state
        Qbar_on = set_Qbar
        Qbar_off = reset_Qbar
        Qbar_score = Qbar_on / Qbar_off if Qbar_off > 0 else float('inf')

        # Calculate overall circuit score
        if scoring_method == 'min_ratio':
            circuit_score = min(Q_score, Qbar_score)
        elif scoring_method == 'geometric_mean':
            circuit_score = np.sqrt(Q_score * Qbar_score)
        elif scoring_method == 'harmonic_mean':
            circuit_score = 2 * Q_score * Qbar_score / (Q_score + Qbar_score)
        else:
            raise ValueError(f"Unknown scoring method: {scoring_method}")

        # Additional metrics
        Q_separation = Q_on - Q_off
        Qbar_separation = Qbar_on - Qbar_off

        score_info = {
            'circuit_score': circuit_score,
            'Q_score': Q_score,
            'Qbar_score': Qbar_score,
            'Q_on': Q_on,
            'Q_off': Q_off,
            'Q_separation': Q_separation,
            'Qbar_on': Qbar_on,
            'Qbar_off': Qbar_off,
            'Qbar_separation': Qbar_separation,
            'scoring_method': scoring_method
        }

        return score_info

    def print_circuit_score(self, results=None, scoring_method='min_ratio'):
        """
        Print detailed circuit scoring information
        """
        score_info = self.get_circuit_score(results, scoring_method)

        print(f"\nSR Latch Circuit Score (Method: {scoring_method})")
        print("=" * 60)
        print(f"Overall Circuit Score: {score_info['circuit_score']:.4f}")
        print()
        print("Individual Output Scores:")
        print(f"  Q Score (Q_on/Q_off):       {score_info['Q_score']:.4f}")
        print(f"  Qbar Score (Qbar_on/Qbar_off): {score_info['Qbar_score']:.4f}")
        print()
        print("Output Values:")
        print(f"  Q when ON (Set):    {score_info['Q_on']:.4f}")
        print(f"  Q when OFF (Reset): {score_info['Q_off']:.4f}")
        print(f"  Q Separation:       {score_info['Q_separation']:.4f}")
        print()
        print(f"  Qbar when ON (Reset): {score_info['Qbar_on']:.4f}")
        print(f"  Qbar when OFF (Set):  {score_info['Qbar_off']:.4f}")
        print(f"  Qbar Separation:      {score_info['Qbar_separation']:.4f}")
        print()

        # Performance interpretation
        if score_info['circuit_score'] > 10:
            performance = "Excellent"
        elif score_info['circuit_score'] > 5:
            performance = "Good"
        elif score_info['circuit_score'] > 2:
            performance = "Fair"
        else:
            performance = "Poor"

        print(f"Performance Rating: {performance}")

        return score_info

    def plot_convergence(self, state_name, results=None):
        """
        Plot convergence trace for a specific state
        """
        if results is None:
            results = self.simulate(verbose=False)

        if state_name not in results:
            print(f"State '{state_name}' not found in results")
            return

        trace = results[state_name]['trace']
        iterations = [t['iteration'] for t in trace]
        Q_vals = [t['Q'] for t in trace]
        Qbar_vals = [t['Qbar'] for t in trace]
        errors = [t['error'] for t in trace]

        try:
            import matplotlib.pyplot as plt

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

            # Plot Q and Qbar convergence
            ax1.plot(iterations, Q_vals, 'b-', label='Q', linewidth=2)
            ax1.plot(iterations, Qbar_vals, 'r-', label='Qbar', linewidth=2)
            ax1.set_xlabel('Iteration')
            ax1.set_ylabel('Output Value')
            ax1.set_title(f'SR Latch Convergence - {state_name}')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # Plot error convergence
            ax2.semilogy(iterations, errors, 'g-', linewidth=2)
            ax2.set_xlabel('Iteration')
            ax2.set_ylabel('Error (log scale)')
            ax2.set_title('Convergence Error')
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()

        except ImportError:
            print("Matplotlib not available. Cannot plot convergence trace.")
            print(f"Final 5 iterations for {state_name}:")
            for t in trace[-5:]:
                print(f"  Iter {t['iteration']:3d}: Q={t['Q']:.6f}, Qbar={t['Qbar']:.6f}, Error={t['error']:.2e}")

    def __str__(self):
        return str([g.name for g in self.used_gates])
