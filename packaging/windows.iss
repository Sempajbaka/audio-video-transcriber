[Setup]
AppId=Local.Transcriber
AppName=Transcriber
AppVersion={#ReleaseVersion}
DefaultDirName={localappdata}\Programs\Transcriber
DefaultGroupName=Transcriber
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
OutputDir=..\installers
OutputBaseFilename=Transcriber-{#ReleaseVersion}-Windows-x64-Setup
Compression=lzma2
SolidCompression=yes
UninstallDisplayIcon={app}\Transcriber.exe

[Files]
Source: "..\dist\Transcriber\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\dist\TranscriberWorker\*"; DestDir: "{app}\engine"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "vendor\ffmpeg\licenses\*"; DestDir: "{app}\licenses\ffmpeg"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}\licenses"; Flags: ignoreversion

[Icons]
Name: "{group}\Transcriber"; Filename: "{app}\Transcriber.exe"

[Run]
Filename: "{app}\Transcriber.exe"; Description: "Launch Transcriber"; Flags: nowait postinstall skipifsilent
