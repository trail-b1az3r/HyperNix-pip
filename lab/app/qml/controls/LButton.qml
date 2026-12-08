import QtQuick
import QtQuick.Controls.Basic
import "../Theme.js" as Theme

// kind: "primary" (white on black text), "default" (grey), "ghost" (text only).
Button {
    id: control
    property string kind: "default"
    property bool compact: false
    implicitHeight: compact ? 26 : 32
    leftPadding: compact ? 10 : 14
    rightPadding: compact ? 10 : 14
    font.pixelSize: compact ? Theme.fontSmall + 1 : Theme.fontBody
    hoverEnabled: true
    focusPolicy: Qt.TabFocus

    contentItem: Text {
        text: control.text
        font: control.font
        color: !control.enabled ? Theme.textFaint
             : control.kind === "primary" ? Theme.black : Theme.text
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
    background: Rectangle {
        radius: Theme.radius
        color: control.kind === "primary"
               ? (!control.enabled ? Theme.selected : control.down ? "#d0d0d0" : control.hovered ? "#e8e8e8" : Theme.white)
               : control.kind === "ghost"
                 ? (control.hovered ? Theme.hover : "transparent")
                 : (control.down ? Theme.selected : control.hovered ? Theme.hover : Theme.raised)
        border.width: control.kind === "default" || control.visualFocus ? 1 : 0
        border.color: control.visualFocus ? Theme.textDim : Theme.borderStrong
    }
}
