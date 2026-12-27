"""Joint definitions in URDF."""

from dataclasses import dataclass, field
from typing import ClassVar, Literal, Unpack, final

from .basic import Origin, URDFBasic
from .elements import Element
from .types import UrdfTypesParams


@final
@dataclass
class Joint(URDFBasic):
    """Joint in URDF."""

    name: str
    parent: str
    child: str
    type: Literal['fixed', 'prismatic', 'revolute', 'continuous', 'floating', 'planar']
    max_speed: float | None = None
    max_load: float | None = None
    bounds: tuple[float, float] | None = None
    axis: tuple[float, float, float] = field(default_factory=lambda: (0, 0, 1))
    origin: Origin = field(default_factory=lambda: Origin())
    depends_on: tuple['Joint', float] | None = None

    TAG: ClassVar[str] = 'joint'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Get URDF parameters.

        Returns:
            XML attributes for this element.
        """
        return {'name': self.name, 'type': self.type}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Build child elements for the joint.

        Returns:
            Child elements in serialization order.
        """
        parent = Element('parent')
        child = Element('child')
        if kwargs.get('sdf'):
            parent.text = self.parent
            child.text = self.child
        else:
            parent.set('link', self.parent)
            child.set('link', self.child)
        children: list[Element] = []
        if self.depends_on:
            limit_source = self.depends_on[0]
            limit_coeff = self.depends_on[1]
            children.append(
                Element(
                    'mimic',
                    {'joint': self.depends_on[0].name, 'multiplier': f'{self.depends_on[1]:.5g}', 'offset': '0'},
                ),
            )
        else:
            limit_source = self
            limit_coeff = 1
        return (
            children
            + [
                parent,
                child,
                self.origin.to_urdf(**kwargs),
            ]
            + (
                [
                    Element('axis', xyz=f'{self.axis[0]:.5g} {self.axis[1]:.5g} {self.axis[2]:.5g}'),
                    Element(
                        'limit',
                        (
                            {
                                'lower': f'{limit_source.bounds[0] * limit_coeff:.5g}',
                                'upper': f'{limit_source.bounds[1] * limit_coeff:.5g}',
                            }
                            if limit_source.bounds
                            else {}
                        ),
                        effort=f'{(limit_source.max_load or 0 / limit_coeff):.5g}',
                        velocity=f'{(limit_source.max_speed or 0 * limit_coeff):.5g}',
                    ),
                ]
                if self.type != 'fixed'
                else []
            )
        )

    _ALLOWED_COMMAND_INTERFACES = Literal['position', 'effort']
    _ALLOWED_STATE_INTERFACES = _ALLOWED_COMMAND_INTERFACES | Literal['velocity', 'acceleration']

    def get_command_urdf(
        self,
        command_interface_name: _ALLOWED_COMMAND_INTERFACES = 'position',
        state_interfaces_names: tuple[_ALLOWED_STATE_INTERFACES, ...] = ('position',),
    ) -> Element:
        """Build the control interface for this joint.

        Returns:
            Command interface element.
        """
        element = Element(self.TAG, {'name': self.name})
        command_interface = Element('command_interface', {'name': command_interface_name})
        bounds_source, bounds_scale = (self, 1) if not self.depends_on else self.depends_on
        if (bounds_source.bounds and command_interface_name == 'position') or (
            command_interface_name == 'effort' and bounds_source.max_load is not None
        ):
            min_bound = Element('param', {'name': 'min'})
            max_bound = Element('param', {'name': 'max'})
            if bounds_source.bounds and command_interface_name == 'position':
                min_bound.text = f'{bounds_source.bounds[0] * bounds_scale:.5g}'
                max_bound.text = f'{bounds_source.bounds[1] * bounds_scale:.5g}'
            if command_interface_name == 'effort' and bounds_source.max_load is not None:
                min_bound.text = f'{-bounds_source.max_load / bounds_scale:.5g}'
                max_bound.text = f'{bounds_source.max_load / bounds_scale:.5g}'
            command_interface.append(min_bound)
            command_interface.append(max_bound)
        element.append(command_interface)
        for state_interface_name in state_interfaces_names:
            state_interface = Element('state_interface', {'name': state_interface_name})
            element.append(state_interface)
        return element
