import QtQuick
import QtQuick.Controls.Basic
import "../Theme.js" as Theme

ComboBox {
    id: control
    implicitHeight: 32
    font.pixelSize: Theme.fontBody
    contentItem: Text {
        leftPadding: 10
        rightPadding: 26
        text: control.displayText
        font: control.font
        color: Theme.text
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
    indicator: Canvas {
        x: control.width - width - 10
        y: control.height / 2 - height / 2
        width: 9
        height: 5
        onPaint: {
            var ctx = getContext("2d");
            ctx.reset();
            ctx.fillStyle = Theme.textDim;
            ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(width, 0); ctx.lineTo(width / 2, height); ctx.closePath(); ctx.fill();
        }
    }
    background: Rectangle {
        radius: Theme.radius
        color: control.hovered ? Theme.hover : Theme.raised
        border.width: 1
        border.color: control.visualFocus ? Theme.textDim : Theme.border
    }
    delegate: ItemDelegate {
        required property var modelData
        required property int index
        width: control.width
        height: 30
        contentItem: Text {
            text: control.textRole ? (Array.isArray(control.model) ? modelData[control.textRole] : model[control.textRole]) : modelData
            color: Theme.text
            font.pixelSize: Theme.fontBody
            verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
        }
        background: Rectangle { color: highlighted || hovered ? Theme.hover : Theme.raised }
        highlighted: control.highlightedIndex === index
    }
    popup: Popup {
        y: control.height + 2
        width: control.width
        implicitHeight: Math.min(contentItem.implicitHeight + 2, 320)
        padding: 1
        contentItem: ListView {
            clip: true
            implicitHeight: contentHeight
            model: control.popup.visible ? control.delegateModel : null
            currentIndex: control.highlightedIndex
        }
        background: Rectangle { color: Theme.raised; border.color: Theme.borderStrong; radius: Theme.radius }
    }
}
