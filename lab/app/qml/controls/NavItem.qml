import QtQuick
import "../Theme.js" as Theme

// A sidebar entry: a small glyph and a label; the current one is lighter.
Rectangle {
    id: root
    property string label
    property string glyph
    property bool current: false
    property int badge: 0
    signal clicked()
    implicitHeight: 34
    radius: Theme.radius
    color: current ? Theme.selected : mouse.containsMouse ? Theme.hover : "transparent"

    Row {
        anchors.verticalCenter: parent.verticalCenter
        anchors.left: parent.left
        anchors.leftMargin: 10
        spacing: 10
        Text {
            width: 16
            text: root.glyph
            color: root.current ? Theme.white : Theme.textDim
            font.pixelSize: 13
            font.family: Theme.mono
            horizontalAlignment: Text.AlignHCenter
        }
        Text {
            text: root.label
            color: root.current ? Theme.white : Theme.text
            font.pixelSize: Theme.fontBody
        }
    }
    Rectangle {
        visible: root.badge > 0
        anchors.right: parent.right
        anchors.rightMargin: 8
        anchors.verticalCenter: parent.verticalCenter
        width: Math.max(18, badgeText.implicitWidth + 8)
        height: 16
        radius: 8
        color: Theme.white
        Text { id: badgeText; anchors.centerIn: parent; text: root.badge; font.pixelSize: 10; color: Theme.black }
    }
    MouseArea {
        id: mouse
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: root.clicked()
    }
}
