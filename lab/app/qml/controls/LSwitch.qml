import QtQuick
import QtQuick.Controls.Basic
import "../Theme.js" as Theme

Switch {
    id: control
    font.pixelSize: Theme.fontBody
    indicator: Rectangle {
        implicitWidth: 34
        implicitHeight: 18
        x: control.leftPadding
        y: parent.height / 2 - height / 2
        radius: 9
        color: control.checked ? Theme.white : Theme.raised
        border.width: 1
        border.color: control.checked ? Theme.white : Theme.borderStrong
        Rectangle {
            x: control.checked ? parent.width - width - 3 : 3
            y: 3
            width: 12
            height: 12
            radius: 6
            color: control.checked ? Theme.black : Theme.textDim
            Behavior on x { NumberAnimation { duration: 90 } }
        }
    }
    contentItem: Text {
        text: control.text
        font: control.font
        color: Theme.text
        verticalAlignment: Text.AlignVCenter
        leftPadding: control.indicator.width + 8
    }
}
