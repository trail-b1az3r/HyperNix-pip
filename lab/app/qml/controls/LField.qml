import QtQuick
import QtQuick.Controls.Basic
import "../Theme.js" as Theme

// A single-line field: a flat dark box with a thin border, no underline.
TextField {
    id: control
    implicitHeight: 32
    leftPadding: 10
    rightPadding: 10
    color: Theme.text
    placeholderTextColor: Theme.textFaint
    selectionColor: "#3a3a3a"
    selectedTextColor: Theme.white
    font.pixelSize: Theme.fontBody
    selectByMouse: true
    background: Rectangle {
        radius: Theme.radius
        color: Theme.raised
        border.width: 1
        border.color: control.activeFocus ? Theme.textDim : Theme.border
    }
}
