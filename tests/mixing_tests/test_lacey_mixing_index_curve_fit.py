import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 
                os.pardir, os.pardir)))
from DEMToolbox.mixing import lacey_mixing_curve, lacey_mixing_curve_fit


class TestLaceyMixingIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up the test class."""
        
        # Store times for testing
        cls.times =  np.linspace(0, 10, 101)


    def test_lacey_mixing_curve_fit_zero(self):
        """Test the lacey_mixing_curve_fit function with zero input."""

        lacey_0 = np.zeros_like(self.times)

        # Fit the curve
        with self.assertWarns(UserWarning) as context:
            results = lacey_mixing_curve_fit(self.times, lacey_0)

        self.assertEqual(
                    str(context.warning),
                    "Lacey mixing curve fit returned flat line, try " \
                    "adjusting the start and end times for the fit."
                )

        k = results[0][0]
        tau = results[0][1]

        # Check that the parameters are close to zero
        self.assertAlmostEqual(k, 0.0, places=5)
        self.assertAlmostEqual(tau, 9.0, places=5)

        self.assertTrue(np.isclose(
            results[1][0, 0], 1.010101190545675e-22, rtol=1e-9, atol=0))
        self.assertTrue(
            np.isclose(results[1][0, 1], 0, rtol=1e-9, atol=0))
        self.assertTrue(
            np.isclose(results[1][1, 0], 0, rtol=1e-9, atol=0))
        self.assertTrue(
            np.isclose(results[1][1, 1], 0, rtol=1e-9, atol=0))

        assert np.all(results[2] == self.times)
        assert np.all(results[3] == lacey_0)
        assert np.all(results[4] == lacey_mixing_curve(self.times, k, tau, lacey_0[0]))


    def test_lacey_mixing_curve_fit_one(self):
        """Test the lacey_mixing_curve_fit function with one input."""

        lacey_1 = np.ones_like(self.times)
        
        # Fit the curve
        with self.assertWarns(UserWarning) as context:
            results = lacey_mixing_curve_fit(self.times, lacey_1)

        self.assertEqual(
                    str(context.warning),
                    "Lacey mixing curve fit returned flat line, try " \
                    "adjusting the start and end times for the fit."
                )

        k = results[0][0]
        tau = results[0][1]

        # Check that the parameters are close to zero
        self.assertAlmostEqual(k, 0.0, places=5)
        self.assertAlmostEqual(tau, 0.0, places=5)

        self.assertTrue(
            np.isclose(results[1][0, 0], 0.0, rtol=1e-9, atol=0))
        self.assertTrue(
            np.isclose(results[1][0, 1], 0.0, rtol=1e-9, atol=0))
        self.assertTrue(
            np.isclose(results[1][1, 0], 0.0, rtol=1e-9, atol=0))
        self.assertTrue(
            np.isclose(results[1][1, 1], 0.0, rtol=1e-9, atol=0))

        assert np.all(results[2] == self.times)
        assert np.all(results[3] == lacey_1)
        assert np.all(results[4] == lacey_mixing_curve(self.times, k, tau, lacey_1[0]))

    def test_lacey_mixing_curve_fit_perfect_fit(self):
        """Test the lacey_mixing_curve_fit for a perfect fit."""

        # Create a perfect fit
        k = 0.5
        tau = 1.0
        m0 = 0.2

        lacey_values = lacey_mixing_curve(self.times, k, tau, m0)
        results = lacey_mixing_curve_fit(self.times, np.array(lacey_values))

        k_fit = results[0][0]
        tau_fit = results[0][1]

        # Check that the parameters are close to the original values
        self.assertAlmostEqual(k, k_fit)
        self.assertAlmostEqual(tau, tau_fit)

        self.assertTrue(
            np.isclose(results[1][0, 0], 
                       2.6892284162063315e-34, rtol=1e-9, atol=0))
        self.assertTrue(
            np.isclose(results[1][0, 1], 
                       5.645886400936941e-34, rtol=1e-9, atol=0))
        self.assertTrue(
            np.isclose(results[1][1, 0], 
                       5.645886400936941e-34, rtol=1e-9, atol=0))
        self.assertTrue(
            np.isclose(results[1][1, 1], 
                       2.249362512991967e-33, rtol=1e-9, atol=0))

        assert np.all(results[2] == self.times)
        assert np.all(results[3] == lacey_values)
        assert np.all(results[4] == lacey_mixing_curve(
            self.times, k_fit, tau_fit, lacey_values[0]
            )
        )

    def test_lacey_mixing_curve_raises(self):
        """Test the lacey_mixing_curve_fit function raises errors for invalid inputs."""

        k = 0.5
        tau = 1.0
        m0 = 0.2

        with self.assertRaises(TypeError) as context:
            lacey_mixing_curve(self.times, "invalid input type", tau, m0)

        self.assertEqual(
            str(context.exception),
            "k must be an integer or float"
        )

        with self.assertRaises(TypeError) as context:
            lacey_mixing_curve(self.times, k, "invalid input type", m0)

        self.assertEqual(
            str(context.exception),
            "tau must be an integer or float"
        )

        with self.assertRaises(TypeError) as context:
            lacey_mixing_curve(self.times, k, tau, "invalid input type")    

        self.assertEqual(
            str(context.exception),
            "m0 must be an integer or float"
        )

    def test_lacey_mixing_curve_fit_raises(self):
        """Test the lacey_mixing_curve_fit function raises errors for invalid inputs."""

        with self.assertRaises(TypeError) as context:
            lacey_mixing_curve_fit(self.times, np.ones_like(self.times), t0="invalid input type")

        self.assertEqual(
            str(context.exception),
            "t0 must be an integer or float"
        )

        with self.assertRaises(TypeError) as context:
            lacey_mixing_curve_fit(self.times, np.ones_like(self.times), tend="invalid input type")

        self.assertEqual(
            str(context.exception),
            "tend must be an integer or float"
        )

        with self.assertRaises(ValueError) as context:
            lacey_mixing_curve_fit(self.times, np.ones(len(self.times)+1))

        self.assertEqual(
            str(context.exception),
            "time and m must be the same length"
        )