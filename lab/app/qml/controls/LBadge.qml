import QtQuick
import "../Theme.js" as Theme

// A small label: "solid" is white on black text, otherwise an outline.
Rectangle {
    property alias text: label.text
    property bool solid: false
    implicitWidth: label.implicitWidth + 12
    implicitHeight: 18
    radius: 4
    color: solid ? Theme.white : "transparent"
    border.width: solid ? 0 : 1
    border.color: Theme.borderStrong
    Text {
        id: label
        anchors.centerIn: parent
        font.pixelSize: Theme.fontSmall
        color: parent.solid ? Theme.black : Theme.textDim
    }
}
