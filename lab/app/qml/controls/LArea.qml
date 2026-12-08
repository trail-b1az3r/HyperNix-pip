import QtQuick
import QtQuick.Controls.Basic
import "../Theme.js" as Theme

// A multi-line field that grows to maxLines, then scrolls.
ScrollView {
    id: root
    property alias text: area.text
    property alias placeholderText: area.placeholderText
    property alias area: area
    property int maxHeight: 220
    property bool monospace: false
    signal submitted()
    implicitHeight: Math.min(maxHeight, Math.max(36, area.implicitHeight))
    clip: true
    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff

    TextArea {
        id: area
        color: Theme.text
        placeholderTextColor: Theme.textFaint
        selectionColor: "#3a3a3a"
        selectedTextColor: Theme.white
        font.pixelSize: Theme.fontBody
        font.family: root.monospace ? Theme.mono : font.family
        wrapMode: TextArea.Wrap
        selectByMouse: true
        leftPadding: 10
        rightPadding: 10
        topPadding: 8
        bottomPadding: 8
        background: Rectangle {
            radius: Theme.radius
            color: Theme.raised
            border.width: 1
            border.color: area.activeFocus ? Theme.textDim : Theme.border
        }
        Keys.onReturnPressed: (event) => {
            if (event.modifiers & Qt.ShiftModifier) { event.accepted = false; return; }
            root.submitted();
        }
    }
}
