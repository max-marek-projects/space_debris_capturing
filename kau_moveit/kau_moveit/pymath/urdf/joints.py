"""Обработка приводов в URDF."""

from dataclasses import dataclass, field
from typing import Any, final
from xml.etree.ElementTree import Element

from typing_extensions import Literal

from .basic import Origin, URDFBasic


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

    def _get_urdf_params(self, short: bool = False) -> dict[str, Any]:
        """Параметры URDF."""
        return {'name': self.name, 'type': self.type}

    def _get_urdf_children(self, short: bool = False) -> list[Element]:
        """Дочерние элементы URDF."""
        if self.depends_on:
            limit_source = self.depends_on[0]
            limit_coeff = self.depends_on[1]
            children: list[Element] = [
                Element(
                    'mimic',
                    {'joint': self.depends_on[0].name, 'multiplier': f'{self.depends_on[1]:.5g}', 'offset': '0'},
                ),
            ]
        else:
            limit_source = self
            limit_coeff = 1
            children = []
        return (
            children
            + [
                Element('parent', link=self.parent),
                Element('child', link=self.child),
                self.origin.to_urdf(),
                Element('axis', xyz=f'{self.axis[0]:.5g} {self.axis[1]:.5g} {self.axis[2]:.5g}'),
            ]
            + (
                [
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
                        effort=f'{(limit_source.max_load / limit_coeff):.5g}',
                        velocity=f'{(limit_source.max_speed * limit_coeff):.5g}',
                    ),
                ]
                if limit_source.max_load and limit_source.max_speed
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
        if self.depends_on:
            mimic = Element('param', {'name': 'mimic'})
            mimic.text = self.depends_on[0].name
            multiplier = Element('param', {'name': 'multiplier'})
            multiplier.text = f'{self.depends_on[1]:.5g}'
            element.append(mimic)
            element.append(multiplier)
        elif self.boarders:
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
