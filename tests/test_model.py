"""Numerical and serialization checks for the spacecraft model."""

from math import pi
from pathlib import Path

import numpy as np
import pytest
from drs_moveit.DRS import DRSManipulator, DRSSystem
from drs_moveit.pymath.bodies import Cylinder
from drs_moveit.pymath.math import Polynomial, TransferFunction
from drs_moveit.pymath.math.matrices import R
from drs_moveit.pymath.robotics import Drive, KUBOMotor
from drs_moveit.pymath.robotics.exceptions import MotorNotFoundError


def test_rotations() -> None:
    """Rotations must preserve length and handedness."""
    for rotate in (R.rotx, R.roty, R.rotz):
        matrix = rotate(pi / 3)
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
        assert np.linalg.det(matrix) == pytest.approx(1)


def test_polynomial_constraints() -> None:
    """Interpolate endpoint positions and velocities."""
    curve = Polynomial.from_points([0, 0, 1, 1], [False, True, False, True], [0, 0, 1, 0])
    assert curve(0.5) == pytest.approx(0.5)
    assert curve.derivative(0) == pytest.approx(0)
    assert curve.derivative(1) == pytest.approx(0)


def test_density() -> None:
    """A cylinder's volume depends on the square of its radius."""
    cylinder = Cylinder.from_density(2.0, 3.0, radius=1.0)
    assert cylinder.mass == pytest.approx(6 * pi)


def test_transfer_function_product() -> None:
    """Series composition multiplies both polynomials and the gains."""
    system = TransferFunction(2, [1, 2], [1, 3])
    product = system * system
    np.testing.assert_allclose(product.numerator, [1, 4, 4])
    np.testing.assert_allclose(product.denominator, [1, 6, 9])
    assert product.gain == pytest.approx(4)


def test_urdf_and_inertia() -> None:
    """Check link references and symmetry of the joint inertia matrix."""
    system = DRSSystem('nozzle.stl')
    robot = system.urdf.to_urdf()
    links = {link.get('name') for link in robot.findall('link')}
    assert robot.tag == 'robot'
    assert robot.findall('joint')
    for joint in robot.findall('joint'):
        for tag in ('parent', 'child'):
            endpoint = joint.find(tag)
            assert endpoint is not None
            assert endpoint.get('link') in links
    inertia = system.manipulator.inertia_matrix
    np.testing.assert_allclose(inertia, inertia.T, atol=1e-10)


def test_trajectory_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reload computed stage angles and separate grids of different resolutions."""
    monkeypatch.chdir(tmp_path)
    system = DRSSystem('nozzle.stl')
    system.STEPS_AMOUNT = 30
    system.STAGE_ANGLES_AMOUNT = 2
    system.get_drives_coords()
    angles = system.stage_angles.copy()
    assert np.ptp(angles) > 0
    system.get_drives_coords(use_cached=True)
    np.testing.assert_allclose(system.stage_angles, angles, atol=1e-5)
    system.STAGE_ANGLES_AMOUNT = 3
    system.get_drives_coords(use_cached=True)
    assert system.stage_angles.shape == (4, 31)


def test_reject_underpowered_motor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject an otherwise viable motor below the requested power threshold."""
    catalog = tmp_path / 'drives.csv'
    catalog.write_text(
        'name,power,torque,start,rpm,current,voltage,km,kw,kp,r,l,efficiency,inertia\n'
        'sample,10,1,1,100,1,10,1,1,1,1,1,90,1\n'
    )
    monkeypatch.setattr(KUBOMotor, 'FILEPATH', str(catalog))
    with pytest.raises(MotorNotFoundError):
        Drive('example').select_motor_from_points([1.0], [0.1], [0.1], [0.1], min_power=20)

    drive = Drive('example')
    lower, upper = drive.select_motor_from_points(iter([1.0]), [0.1], [0.1], [0.1])
    assert drive.motor.name == 'sample'
    assert 0 <= lower < upper


def test_position_jacobian() -> None:
    """Compare analytic derivatives to central differences away from the origin."""
    arm = DRSManipulator()
    q = np.array([0.2, 0.3, 0.5, 0.15, 0.05])
    arm.q = tuple(map(float, q))
    jacobian = arm.jacobian[:3]
    step = 1e-6
    for column, offset in enumerate(np.eye(arm.dof) * step):
        arm.q = tuple(map(float, q + offset))
        forward = arm.fkine[:3, 3]
        arm.q = tuple(map(float, q - offset))
        backward = arm.fkine[:3, 3]
        np.testing.assert_allclose(jacobian[:, column], (forward - backward) / (2 * step), atol=1e-8)
