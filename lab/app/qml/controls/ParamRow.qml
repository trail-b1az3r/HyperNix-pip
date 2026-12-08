import QtQuick
import QtQuick.Layouts
import "../Theme.js" as Theme

// A labelled slider with its value: sampling and load settings.
ColumnLayout {
    id: root
    property string label
    property string hint
    property real from: 0
    property real to: 1
    property real step: 0.01
    property real value: 0
    property int decimals: 2
    property string suffix: ""
    signal moved(real value)
    spacing: 2
    Layout.fillWidth: true

    RowLayout {
        Layout.fillWidth: true
        LLabel { text: root.label; Layout.fillWidth: true }
        LLabel {
            kind: "dim"
            text: root.decimals > 0 ? root.value.toFixed(root.decimals) + root.suffix : Math.round(root.value) + root.suffix
        }
    }
    LSlider {
        Layout.fillWidth: true
        from: root.from
        to: root.to
        stepSize: root.step
        value: root.value
        onMoved: root.moved(value)
    }
    LLabel { visible: root.hint !== ""; kind: "faint"; text: root.hint; Layout.fillWidth: true }
}
