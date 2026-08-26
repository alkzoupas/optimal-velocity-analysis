"""Compute a prescribed-path optimal velocity lap and compare telemetry.

This implements the practical discrete form of Velenis and Tsiotras,
"Optimal Velocity Profile Generation for Given Acceleration Limits."
The optimizer assumes the path geometry is fixed and spends the available
friction ellipse between lateral and longitudinal acceleration.

Package layout: geometry, optimizer, osm, assetto, trackattack, imu,
comparison, zones, coaching, streaming, live, estimator, raceline,
csvimport, demo, bundle, conformance, cli.
See optimal_velocity.py (compatibility shim) for backward-compatible imports.
"""
