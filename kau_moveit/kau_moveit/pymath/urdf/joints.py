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
        if self.depends_on:
            limit_source = self.depends_on[0]
            limit_coeff = self.depends_on[1]
            # children: list[Element] = [
            #     Element(
            #         'mimic',
            #         {'joint': self.depends_on[0].name, 'multiplier': f'{self.depends_on[1]:.5g}', 'offset': '0'},
            #     ),
            # ]
        else:
            limit_source = self
            limit_coeff = 1
        children: list[Element] = []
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

    def get_command_urdf(
        self,
        command_interface_name: Literal['position'] = 'position',
        state_interface_name: Literal['position'] = 'position',
    ) -> Element:
        """Получить представление URDF для управления двигателем."""
        element = Element(self.TAG, {'name': self.name})
        if self.boarders:
            command_interface = Element('command_interface', {'name': command_interface_name})
            min_boarder = Element('param', {'name': 'min'})
            min_boarder.text = f'{self.boarders[0]:.5g}'
            max_boarder = Element('param', {'name': 'max'})
            max_boarder.text = f'{self.boarders[1]:.5g}'
            command_interface.append(min_boarder)
            command_interface.append(max_boarder)
            element.append(command_interface)
        state_interface = Element('state_interface', {'name': state_interface_name})
        element.append(state_interface)
        return element
