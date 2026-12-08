; Inno Setup script for DownBad Atlas. Built by the GitHub workflow:
;   ISCC /DAppVersion=0.98 installer\atlas.iss
#ifndef AppVersion
  #define AppVersion "0.0"
#endif

[Setup]
AppId={{6B0E2B7C-5E0B-4E0E-9B1D-DA7A5A71A5E1}
AppName=DownBad Atlas
AppVersion={#AppVersion}
AppPublisher=DownBad
DefaultDirName={autopf}\DownBad Atlas
DefaultGroupName=DownBad Atlas
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\DownBadAtlas.exe
SetupIconFile=..\assets\icon.ico
OutputDir=..\dist
OutputBaseFilename=DownBadAtlas-Setup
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
FinishedLabel=Setup has finished installing DownBad Atlas.%n%nAtlas also needs DayZ and DayZ Tools (both from Steam). The Settings screen in Atlas shows what is still missing.%n%nYour maps and settings are kept in C:\DownBadAtlas and are not removed when you uninstall.
