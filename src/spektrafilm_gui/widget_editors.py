from __future__ import annotations

from typing import Any

from qtpy import QtCore, QtGui, QtWidgets

QPointF = getattr(QtCore, 'QPointF')
QRect = getattr(QtCore, 'QRect')
QSize = getattr(QtCore, 'QSize')

from spektrafilm_gui.theme_palette import (
    BOOL_EDITOR_BORDER_CHECKED,
    BOOL_EDITOR_BORDER_UNCHECKED,
    BOOL_EDITOR_CHECKED_DISABLED,
    BOOL_EDITOR_CHECKED_ENABLED,
    BOOL_EDITOR_CHECKMARK,
    BOOL_EDITOR_FILL_DISABLED,
    BOOL_EDITOR_FILL_ENABLED,
    BOOL_EDITOR_HOVER_BG,
)
from spektrafilm_gui.icons import RESET_ICON_SIZE, reset_icon
from spektrafilm_gui.theme import resolve_theme_qcolor


class FloatEditor(QtWidgets.QDoubleSpinBox):
    def __init__(self, *, decimals: int = 2, minimum: float = -1_000_000.0, maximum: float = 1_000_000.0):
        super().__init__()
        self.setDecimals(decimals)
        self.setMinimum(minimum)
        self.setMaximum(maximum)
        self.setKeyboardTracking(False)
        self.setFixedHeight(24)

    @property
    def value(self) -> float:
        return super().value()

    @value.setter
    def value(self, value: float) -> None:
        self.setValue(value)


class IntEditor(QtWidgets.QSpinBox):
    def __init__(self, *, minimum: int = -1_000_000, maximum: int = 1_000_000):
        super().__init__()
        self.setMinimum(minimum)
        self.setMaximum(maximum)
        self.setKeyboardTracking(False)
        self.setFixedHeight(24)

    @property
    def value(self) -> int:
        return super().value()

    @value.setter
    def value(self, value: int) -> None:
        self.setValue(value)


class BoolEditor(QtWidgets.QCheckBox):
    def __init__(self):
        super().__init__()
        self.setText('')
        self.setMouseTracking(True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.setFixedHeight(24)

    @property
    def value(self) -> bool:
        return self.isChecked()

    @value.setter
    def value(self, value: bool) -> None:
        self.setChecked(value)

    def sizeHint(self):  # noqa: N802 - Qt API name
        return QSize(24, 24)

    def minimumSizeHint(self):  # noqa: N802 - Qt API name
        return self.sizeHint()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QtGui.QPainter(self)
        try:
            painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

            indicator_rect = self._indicator_rect()
            is_enabled = self.isEnabled()
            is_hovered = is_enabled and self.underMouse()
            fill_color = resolve_theme_qcolor(
                BOOL_EDITOR_HOVER_BG if is_hovered else BOOL_EDITOR_FILL_ENABLED if is_enabled else BOOL_EDITOR_FILL_DISABLED,
            )
            checked_color = resolve_theme_qcolor(
                BOOL_EDITOR_HOVER_BG if is_hovered else BOOL_EDITOR_CHECKED_ENABLED if is_enabled else BOOL_EDITOR_CHECKED_DISABLED,
            )
            border_color = resolve_theme_qcolor(BOOL_EDITOR_BORDER_CHECKED if self.isChecked() else BOOL_EDITOR_BORDER_UNCHECKED)

            painter.setPen(QtGui.QPen(border_color, 1))
            painter.setBrush(checked_color if self.isChecked() else fill_color)
            painter.drawRect(indicator_rect)

            if self.isChecked():
                self._draw_check_mark(painter, indicator_rect)
        finally:
            painter.end()

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().leaveEvent(event)
        self.update()

    def _indicator_rect(self):
        return QRect(1, max(1, (self.height() - 14) // 2), 14, 14)

    @staticmethod
    def _draw_check_mark(painter: QtGui.QPainter, indicator_rect) -> None:
        painter.setPen(
            QtGui.QPen(resolve_theme_qcolor(BOOL_EDITOR_CHECKMARK), 1.6, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin),
        )
        painter.drawLine(
            QPointF(indicator_rect.left() + 3.0, indicator_rect.center().y() + 0.5),
            QPointF(indicator_rect.left() + 6.0, indicator_rect.bottom() - 3.5),
        )
        painter.drawLine(
            QPointF(indicator_rect.left() + 6.0, indicator_rect.bottom() - 3.5),
            QPointF(indicator_rect.right() - 2.5, indicator_rect.top() + 3.5),
        )


class EnumEditor(QtWidgets.QComboBox):
    def __init__(self, values: list[str]):
        super().__init__()
        self.addItems(values)

    @property
    def value(self) -> str:
        return self.currentText()

    @value.setter
    def value(self, value: str) -> None:
        index = self.findText(value)
        if index >= 0:
            self.setCurrentIndex(index)
        else:
            raise ValueError(f"{value!r} is not a valid option")


class TupleEditor(QtWidgets.QWidget):
    def __init__(self, editors: list[QtWidgets.QWidget]):
        super().__init__()
        self._editors = editors
        layout = QtWidgets.QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        for editor in self._editors:
            editor.setMinimumWidth(56)
            editor.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
            layout.addWidget(editor)
        self.setLayout(layout)

    @property
    def editors(self) -> tuple[QtWidgets.QWidget, ...]:
        return tuple(self._editors)

    @property
    def value(self) -> tuple[Any, ...]:
        return tuple(editor.value for editor in self._editors)

    @value.setter
    def value(self, value: tuple[Any, ...]) -> None:
        for editor, component in zip(self._editors, value, strict=True):
            editor.value = component

    def setToolTip(self, text: str) -> None:  # noqa: N802 - Qt API name
        super().setToolTip(text)
        for editor in self._editors:
            editor.setToolTip(text)


class FloatTupleEditor(TupleEditor):
    def __init__(self, length: int, *, decimals: int = 2, minimum: float = -1_000_000.0, maximum: float = 1_000_000.0):
        super().__init__([FloatEditor(decimals=decimals, minimum=minimum, maximum=maximum) for _ in range(length)])


class IntTupleEditor(TupleEditor):
    def __init__(self, length: int, *, minimum: int = -1_000_000, maximum: int = 1_000_000):
        super().__init__([IntEditor(minimum=minimum, maximum=maximum) for _ in range(length)])


RESET_BUTTON_SIZE = 18
# Shown on the reset button when the icon is not available.
RESET_BUTTON_FALLBACK_TEXT = '\u21ba'


def _leaf_editors(editor: QtWidgets.QWidget) -> list[QtWidgets.QWidget]:
    editors = getattr(editor, '_editors', None)
    if editors is None:
        return [editor]
    return [leaf for child in editors for leaf in _leaf_editors(child)]


def _same_value(editor: QtWidgets.QWidget, value: Any, default: Any) -> bool:
    """Whether ``value`` is what ``editor`` shows when it is set to ``default``."""
    if isinstance(value, tuple) or isinstance(default, tuple):
        editors = getattr(editor, '_editors', None)
        if editors is None or not isinstance(value, tuple) or not isinstance(default, tuple):
            return value == default
        if not len(editors) == len(value) == len(default):
            return False
        return all(_same_value(child, item, item_default) for child, item, item_default in zip(editors, value, default))
    if isinstance(editor, QtWidgets.QDoubleSpinBox):
        # The editor rounds to its decimals, so half a step is not a change.
        return abs(float(value) - float(default)) <= 0.5 * 10.0 ** -editor.decimals() + 1e-12
    return value == default


class ResettableField(QtWidgets.QWidget):
    """An editor with a button that puts its default value back.

    The button is shown only while the value differs from the default, and
    keeps its place in the row when hidden so that the editor does not move.
    """

    def __init__(self, editor: QtWidgets.QWidget):
        super().__init__()
        self._editor = editor
        self._default: Any = None
        self._has_default = False

        self.reset_button = QtWidgets.QToolButton()
        self.reset_button.setProperty('role', 'fieldReset')
        self.reset_button.setAutoRaise(True)
        self.reset_button.setFocusPolicy(QtCore.Qt.NoFocus)
        self.reset_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.reset_button.setFixedSize(RESET_BUTTON_SIZE, RESET_BUTTON_SIZE)
        icon = reset_icon()
        if icon.isNull():
            self.reset_button.setText(RESET_BUTTON_FALLBACK_TEXT)
        else:
            self.reset_button.setIcon(icon)
            self.reset_button.setIconSize(QSize(RESET_ICON_SIZE, RESET_ICON_SIZE))
        size_policy = self.reset_button.sizePolicy()
        size_policy.setRetainSizeWhenHidden(True)
        self.reset_button.setSizePolicy(size_policy)
        self.reset_button.setVisible(False)
        self.reset_button.clicked.connect(self.reset)

        editor_policy = editor.sizePolicy()
        editor_grows = editor_policy.horizontalPolicy() != QtWidgets.QSizePolicy.Fixed
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(editor, 1 if editor_grows else 0)
        if not editor_grows:
            # Keep the editor where it was and the button at the end of the row.
            layout.addStretch(1)
        layout.addWidget(self.reset_button, 0, QtCore.Qt.AlignVCenter)
        # Lay the field out as its editor would be. A crowded form shrinks an editor to its
        # minimum height, which a field of fixed height would not allow, and styles space
        # rows by control type.
        field_policy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        field_policy.setControlType(editor_policy.controlType())
        self.setSizePolicy(field_policy)

        for leaf in _leaf_editors(editor):
            for signal_name in ('toggled', 'currentTextChanged', 'valueChanged'):
                signal = getattr(leaf, signal_name, None)
                if signal is not None and hasattr(signal, 'connect'):
                    signal.connect(self._refresh)
                    break

    @property
    def editor(self) -> QtWidgets.QWidget:
        return self._editor

    @property
    def default(self) -> Any:
        return self._default

    def set_default(self, value: Any) -> None:
        self._default = value
        self._has_default = True
        self.reset_button.setToolTip(f'Reset to default: {_format_default(value)}')
        self._refresh()

    def set_compact(self) -> None:
        """Take only the room of the editor and the button, for fields that share a row."""
        size_policy = self.sizePolicy()
        size_policy.setHorizontalPolicy(QtWidgets.QSizePolicy.Maximum)
        self.setSizePolicy(size_policy)

    def is_modified(self) -> bool:
        return self._has_default and not _same_value(self._editor, self._editor.value, self._default)

    def reset(self) -> None:
        if not self._has_default:
            return
        self._editor.value = self._default
        # A choice made by the user is announced with this signal, which setting the value does not emit.
        activated = getattr(self._editor, 'textActivated', None)
        if activated is not None:
            activated.emit(self._editor.currentText())

    def _refresh(self, *_args) -> None:
        self.reset_button.setVisible(self.is_modified())


def _format_default(value: Any) -> str:
    if isinstance(value, tuple):
        return ', '.join(_format_default(item) for item in value)
    if isinstance(value, bool):
        return 'on' if value else 'off'
    if isinstance(value, float):
        return f'{value:g}'
    return str(value)
