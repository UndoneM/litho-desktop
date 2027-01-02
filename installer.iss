#define Product "计算光刻研究工具"
#define Version "2.28"
#define ExeName Product + ".exe"

[Setup]
AppId={{1EED47D0-101A-4B9E-8AE4-460EE471C321}
AppName={#Product}
AppVersion={#Version}
AppVerName={#Product} V{#Version}
VersionInfoVersion={#Version}.0.0
VersionInfoProductName={#Product}
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\LithoDesktop-v228
UsePreviousAppDir=yes
UsePreviousTasks=yes
AlwaysShowDirOnReadyPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupArchitecture=x64
DisableProgramGroupPage=yes
Uninstallable=yes
UninstallDisplayIcon={app}\{#ExeName}
SetupIconFile=app.ico
OutputDir=..\{#Product}-{#Version}
OutputBaseFilename=LithoDesktop-Setup-x64
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "zhcn"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "dist-v228\{#Product}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\{#Product}"; Filename: "{app}\{#ExeName}"; WorkingDir: "{app}"
Name: "{userdesktop}\{#Product}"; Filename: "{app}\{#ExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Code]
{ 安装完成后只清理指向本次安装目录的旧入口，保留用户改过目标的同名快捷方式。 }
procedure RemoveOldShortcut(const LinkPath: String);
var
  Shell, Link: Variant;
begin
  if not FileExists(LinkPath) then Exit;
  try
    Shell := CreateOleObject('WScript.Shell');
    Link := Shell.CreateShortcut(LinkPath);
    if CompareText(Link.TargetPath, ExpandConstant('{app}\{#ExeName}')) = 0 then
      if not DeleteFile(LinkPath) then Log('Cannot remove old shortcut: ' + LinkPath);
  except
    Log('Cannot inspect old shortcut: ' + GetExceptionMessage);
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep <> ssPostInstall then Exit;
  RemoveOldShortcut(ExpandConstant('{userprograms}\{#Product} V2.25.lnk'));
  RemoveOldShortcut(ExpandConstant('{userdesktop}\{#Product} V2.25.lnk'));
  { 自 V2.26 起入口不带版本号。开始菜单和选中的桌面入口已由 [Icons] 覆盖。 }
  if not WizardIsTaskSelected('desktopicon') then
    RemoveOldShortcut(ExpandConstant('{userdesktop}\{#Product}.lnk'));
end;
