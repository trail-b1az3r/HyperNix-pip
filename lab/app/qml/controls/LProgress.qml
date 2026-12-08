import QtQuick
import "../Theme.js" as Theme

Rectangle {
    id: bar
    property real value: 0          // 0..1
    property bool busy: false       // no known total: a moving segment
    implicitHeight: 4
    radius: 2
    color: Theme.border
    clip: true
    Rectangle {
        id: fill
        height: bar.height
        radius: 2
        color: Theme.white
        width: bar.busy ? bar.width * 0.25 : bar.width * Math.max(0, Math.min(1, bar.value))
        x: 0
        SequentialAnimation on x {
            running: bar.busy && bar.visible
            loops: Animation.Infinite
            NumberAnimation { from: -fill.width; to: bar.width; duration: 1200 }
        }
    }
}
