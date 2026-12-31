from __future__ import annotations
import rich_click as click
from rich.console import Console, Group
from rich.panel import Panel
from rich.traceback import Traceback
from rich.theme import Theme
from rich.text import Text

import sys

class TMTError(click.ClickException):
    def __init__(self, title: str, detail: str, color: str = 'red', hint: str | None = None, code: int = 1):
        super().__init__(detail)
        self.exit_code = code
        
        self.title = title
        self.hint = hint
        self.color = color

    def show(self, file = None) -> None:
        console = Console(file = file, stderr = True, theme = Theme({
            'traceback.border': self.color,
            'traceback.border.syntax_error': self.color,
            'traceback.title': f'bold {self.color}',
            'traceback.exc_type': f'bold {self.color}',
            'traceback.exc_value': 'white',
            'traceback.offset': f'bold {self.color}',
        }))

        group = [Text.from_markup(f'[white]{self.clean(self.format_message())}[/white]')]

        if self.__cause__ is not None:
            group.append(Text.from_markup('\n\n[bold italic][====Traceback====][/bold italic]\n'))
            group.append(
                Traceback.from_exception(
                    type(self.__cause__),
                    self.__cause__,
                    self.__cause__.__traceback__,
                    width = None
                )
            )

        if self.hint:
            group.append(Text(''))
            group.append(Text.from_markup(f"[italic dim]Hint: {self.clean(self.hint)}[/italic dim]"))

        console.print()
        console.print(
            Panel(
                Group(*group),
                title = f'[bold {self.color}]{self.clean(self.title)}[/bold {self.color}]',
                title_align = 'left',
                border_style = f'{self.color}'
            )
        )

        console.print()

    # manifests and logs store str(error), which should not carry markup
    def __str__(self) -> str: return self.plain()

    def plain(self) -> str:
        from tmt.util.base import texts
        return texts.strip_markup(self.clean(self.format_message()))
    
    def show_plain(self, file = None) -> None:
        click.echo(self.plain(), file = file, err = True)

    def clean(self, msg: str) -> str:
        from tmt.util.base import texts
        return texts.printable(msg.replace('\0', '\\0'))  # what a user typed must not drive the terminal

    def throw(self):
        self.show()
        sys.exit(self.exit_code)

    @staticmethod
    def error(message: str, title: str = 'Error!', hint: str | None = None, code: int = 1):
        return TMTError(title, message, 'red', hint, code)

    @staticmethod
    def warn(message: str, title: str = 'Warning', hint: str | None = None, code: int = 1):
        return TMTError(title, message, 'yellow', hint, code)

    @staticmethod
    def info(message: str, title: str = 'Info', hint: str | None = None, code: int = 1):
        return TMTError(title, message, 'dim', hint, code)
