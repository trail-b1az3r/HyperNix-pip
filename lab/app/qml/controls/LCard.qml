import QtQuick
import "../Theme.js" as Theme

Rectangle {
    default property alias content: inner.data
    property int padding: 14
    color: Theme.panel
    radius: Theme.radius + 2
    border.color: Theme.border
    border.width: 1
    implicitHeight: inner.childrenRect.height + 2 * padding
    Item {
        id: inner
        anchors.fill: parent
        anchors.margins: parent.padding
    }
}
