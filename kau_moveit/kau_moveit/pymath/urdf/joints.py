"""Обработка приводов в URDF."""

from dataclasses import dataclass, field
from typing import Any, final
from xml.etree.ElementTree import Element

from typing_extensions import Literal, Unpack

from .basic import Origin, URDFBasic
from .types import UrdfTypesParams


@final
@dataclass
class Joint(URDFBasic):
    """Привод в URDF."""

    name: str
    parent: str
    child: str
    type: Literal['fixed', 'prismatic', 'revolute', 'continuous', 'floating', 'planar']
    max_speed: float | None = None
    max_load: float | None = None
    boarders: tuple[float, float] | None = None
    axis: tuple[float, float, float] = field(default_factory=lambda: (0, 0, 1))
    origin: Origin = field(default_factory=lambda: Origin())
    depends_on: tuple['Joint', float] | None = None

    TAG = 'joint'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, Any]:
        """Параметры URDF."""
        return {'name': self.name, 'type': self.type}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Дочерние элементы URDF."""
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
                            dict(
                                lower=f'{limit_source.boarders[0] * limit_coeff:.5g}',
                                upper=f'{limit_source.boarders[1] * limit_coeff:.5g}',
                            )
                            if limit_source.boarders
                            else {}
                        ),
                        effort=f'{(limit_source.max_load or 0 / limit_coeff):.5g}',
                        velocity=f'{(limit_source.max_speed or 0 * limit_coeff):.5g}',
                    ),
                ]
                if not self.type == 'fixed'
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
        """Получить представление URDF для управления двигателем."""
        element = Element(self.TAG, {'name': self.name})
        command_interface = Element('command_interface', {'name': command_interface_name})
        boarders_source, boarders_scale = (self, 1) if not self.depends_on else self.depends_on
        if (boarders_source.boarders and command_interface_name == 'position') or (
            command_interface_name == 'effort' and boarders_source.max_load is not None
        ):
            min_boarder = Element('param', {'name': 'min'})
            max_boarder = Element('param', {'name': 'max'})
            if boarders_source.boarders and command_interface_name == 'position':
                min_boarder.text = f'{boarders_source.boarders[0] * boarders_scale:.5g}'
                max_boarder.text = f'{boarders_source.boarders[1] * boarders_scale:.5g}'
            if command_interface_name == 'effort' and boarders_source.max_load is not None:
                min_boarder.text = f'{-boarders_source.max_load / boarders_scale:.5g}'
                max_boarder.text = f'{boarders_source.max_load / boarders_scale:.5g}'
            command_interface.append(min_boarder)
            command_interface.append(max_boarder)
        element.append(command_interface)
        for state_interface_name in state_interfaces_names:
            state_interface = Element('state_interface', {'name': state_interface_name})
            element.append(state_interface)
        return element
