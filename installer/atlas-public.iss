; Inno Setup script for the free DownBad Atlas map generator (public edition). Built by the GitHub workflow:
;   ISCC /DAppVersion=1.0 installer\atlas.iss
#ifndef AppVersion
  #define AppVersion "0.0"
#endif

[Setup]
AppId={{3F1C8D2A-7B44-4C61-A0E5-5D2B9E6C7F10}
AppName=DownBad Atlas
AppVersion={#AppVersion}
AppPublisher=DownBad
DefaultDirName={autopf}\DownBad Atlas Map Generator
DefaultGroupName=DownBad Atlas Map Generator
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\DownBadAtlas.exe
SetupIconFile=..\assets\icon.ico
OutputDir=..\dist
OutputBaseFilename=DownBadAtlas-MapGenerator-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
LicenseFile=..\LICENSE.txt
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop icon"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\dist\DownBadAtlas\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "..\README.md"; DestDir: "{app}"; DestName: "README.txt"; Flags: ignoreversion
Source: "..\LICENSE.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\THIRD-PARTY-NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\DownBad Atlas"; Filename: "{app}\DownBadAtlas.exe"
Name: "{group}\Uninstall DownBad Atlas"; Filename: "{uninstallexe}"
Name: "{autodesktop}\DownBad Atlas"; Filename: "{app}\DownBadAtlas.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\DownBadAtlas.exe"; Description: "Start DownBad Atlas"; Flags: nowait postinstall skipifsilent shellexec

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Messages]
FinishedLabel=Setup has finished installing DownBad Atlas.%n%nAtlas also needs DayZ and DayZ Tools (both from Steam). Atlas shows what is still missing when it starts.%n%nYour maps and settings are kept in C:\DownBadAtlasMaps and are not removed when you uninstall.
