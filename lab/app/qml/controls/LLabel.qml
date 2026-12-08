import QtQuick
import "../Theme.js" as Theme

// Text in the app's styles: "title", "heading", "body", "dim", "faint", "mono".
Text {
    property string kind: "body"
    color: kind === "dim" ? Theme.textDim : kind === "faint" ? Theme.textFaint
         : (kind === "title" || kind === "heading") ? Theme.white : Theme.text
    font.pixelSize: kind === "title" ? Theme.fontTitle : kind === "heading" ? Theme.fontLarge
                  : (kind === "dim" || kind === "faint") ? Theme.fontSmall + 1 : Theme.fontBody
    font.weight: kind === "title" || kind === "heading" ? Font.DemiBold : Font.Normal
    font.family: kind === "mono" ? Theme.mono : font.family
    wrapMode: Text.WordWrap
    linkColor: Theme.white
    textFormat: Text.PlainText
}
