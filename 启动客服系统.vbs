Option Explicit

Dim fso, shell, root, ps1, command, extra
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

root = fso.GetParentFolderName(WScript.ScriptFullName)
ps1 = root & "\scripts\launch.ps1"
extra = ""
If WScript.Arguments.Named.Exists("noopen") Then
    extra = " -NoOpen"
End If

command = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File " & Chr(34) & ps1 & Chr(34) & extra
shell.Run command, 0, False
