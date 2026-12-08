import QtQuick
import QtQuick.Controls.Basic
import "../Theme.js" as Theme

// A ListView with a thin scrollbar in the app's greys.
ListView {
    clip: true
    boundsBehavior: Flickable.StopAtBounds
    spacing: 2
    ScrollBar.vertical: ScrollBar {
        policy: ScrollBar.AsNeeded
        contentItem: Rectangle { implicitWidth: 6; radius: 3; color: Theme.borderStrong }
        background: Item {}
    }
}
