"""Модель в Adams."""

import Adams  # type: ignore[import-not-found]

if __name__ == '__main__':
    m = Adams.Models.create(name='oscillator_py')
    d = Adams.defaults
    d.units.length = 'inch'
    d.units.mass = 'pound_mass'
    d.units.time = 'second'
    d.units.angle = 'degrees'
    d.units.force = 'pound_force'

    grav = m.Forces.createGravity()
    grav.xyz_component_gravity = [0, -386.0, 0]

    mat = m.Materials.create(
        name='steel',
        adams_id=1,
        youngs_modulus=3.002281171e07,
        poissons_ratio=0.29,
        density=0.2818290049,
    )

    # ----------------------------------- ground -----------------------------------!
    ground = m.Parts['ground']
    d.coordinate_system = ground
    mar1 = ground.Markers.create(
        name='MARKER_1',
        adams_id=1,
        location=[0, 0, 0],
        orientation=[180, 90, 180],
    )
    mar10 = ground.Markers.create(
        name='MARKER_10',
        adams_id=10,
        location=[0, 0, 0],
        orientation=[0, 90, 0],
    )

    g7 = ground.Geometries.createFrustum(name='FRUSTUM_7', center_marker=mar10, adams_id=7)
    g7.top_radius = 8
    g7.bottom_radius = 0
    g7.angle_extent = 360
    g7.length = -13.8564064606
    g7.side_count_for_body = 30
    g7.segment_count_for_ends = 0

    # ------------------------------------ rod -------------------------------------!
    d.coordinate_system = ground
    p2 = m.Parts.createRigidBody(name='rod', adams_id=2, location=[0, 0, 0], orientation=[330, 0, 0])
    p2.material_type = mat

    d.coordinate_system = p2
    mar21 = p2.Markers.create(
        name='MARKER_1',
        adams_id=2,
        location=[0, 0, 0],
        orientation=[180, 90, 180],
    )
    mar23 = p2.Markers.create(
        name='MARKER_3',
        adams_id=5,
        location=[0, 0, 0],
        orientation=[210, 90, 180],
    )
    mar22 = p2.Markers.create(
        name='MARKER_2',
        adams_id=6,
        location=[0, 0, 0],
        orientation=[180, 90, 180],
    )
    mar24 = p2.Markers.create(name='MARKER_4', location=[0, 8, 0], orientation=[0, 90.0, 0])

    g1 = p2.Geometries.createCylinder(name='CYLINDER_1', center_marker=mar21, adams_id=1)
    g1.radius = 0.25
    g1.angle_extent = 360
    g1.length = 16
    g1.side_count_for_body = 20
    g1.segment_count_for_ends = 20
    # ----------------------------------- slider -----------------------------------!
    d.coordinate_system = ground
    p3 = m.Parts.createRigidBody(
        name='slider',
        adams_id=3,
        location=[4, 6.9282032303, 0],
        orientation=[0, 0, 0],
    )
    p3.material_type = mat

    d.coordinate_system = p3
    mar31 = p3.Markers.create(name='MARKER_1', adams_id=7, location=[0, 0, 0], orientation=[0, 0, 0])
    mar32 = p3.Markers.create(
        name='MARKER_2',
        adams_id=9,
        location=[0, 0, 0],
        orientation=[150, 90, 180],
    )

    g31 = p3.Geometries.createEllipsoid(name='SPHERE_1', center_marker=mar31)
    g31.x_scale_factor = 2
    g31.y_scale_factor = 2
    g31.z_scale_factor = 2

    # ----------------------------------- Joints -----------------------------------!
    j2 = m.Constraints.createRevolute(
        name='JOINT_2',
        i_marker_name='.oscillator_py.rod.MARKER_3',
        j_marker_name='.oscillator_py.ground.MARKER_1',
        adams_id=4,
    )

    # ---------------------------------- Motions -----------------------------------!
    mo2 = m.Constraints.createJointMotion(name='MOTION_7', joint_name='.oscillator_py.JOINT_2', adams_id=7)
    mo2.function = '(120*2*pi/60) * time'
