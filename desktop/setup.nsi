Unicode true
RequestExecutionLevel user
SetCompressor /SOLID lzma
SetCompressorDictSize 16
!include MUI2.nsh
!include x64.nsh
!include WinVer.nsh
!include FileFunc.nsh
!define APP "LowSpecLLM"
!define KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\LowSpecLLM"
Name "LowSpecLLM ${VERSION}"
OutFile "${OUTPUT}"
InstallDir "$LOCALAPPDATA\Programs\LowSpecLLM"
InstallDirRegKey HKCU "${KEY}" "InstallLocation"
BrandingText "LowSpecLLM   /   Windows x64"
VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "LowSpecLLM"
VIAddVersionKey "FileDescription" "LowSpecLLM • Windows x64"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "LegalCopyright" "LowSpecLLM Contributors"
!define MUI_ABORTWARNING
!define MUI_DIRECTORYPAGE_TEXT_TOP "选择本地可写的安装目录。模型也会下载到这里。安装后可以先查看方案和下载量，再决定使用哪个模型。建议为模型预留 1 至 10 GB。"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\LowSpecLLM-Desktop.exe"
!define MUI_FINISHPAGE_RUN_TEXT "启动 LowSpecLLM，检测这台电脑"
!insertmacro MUI_PAGE_FINISH
!define MUI_UNCONFIRMPAGE_TEXT_TOP "将移除程序、内置组件和快捷方式。已下载的模型、引擎与个人设置会保留在原目录中。"
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"
Var portable
Function .onInit
  ${IfNot} ${IsNativeAMD64}
  ${OrIfNot} ${AtLeastWin10}
    MessageBox MB_ICONSTOP "此版本需要 Windows 10 或 11 的 x64 电脑。" /SD IDOK
    Abort
  ${EndIf}
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/PORTABLE" $1
  ${IfNot} ${Errors}
    StrCpy $portable "yes"
  ${EndIf}
FunctionEnd

Section
  SetShellVarContext current
  StrLen $0 "$INSTDIR"
  ${If} $0 > 140
    MessageBox MB_ICONSTOP "安装路径过长，请选择一个较短的路径。" /SD IDOK
    Abort
  ${EndIf}
  ${If} ${FileExists} "$INSTDIR\*.*"
  ${AndIfNot} ${FileExists} "$INSTDIR\.lowspecllm-install"
    MessageBox MB_ICONSTOP "请使用空文件夹，以免覆盖其他文件。" /SD IDOK
    Abort
  ${EndIf}
  SetOutPath "$INSTDIR"
  FileOpen $0 "$INSTDIR\.lowspecllm-install" w
  ${If} ${Errors}
    MessageBox MB_ICONSTOP "该目录不可写，请选择其他位置。" /SD IDOK
    Abort
  ${EndIf}
  FileWrite $0 "LowSpecLLM ${VERSION}"
  FileClose $0
  File /r "${PAYLOAD}\*"
  SetOutPath "$INSTDIR"
  ${If} $portable != "yes"
    ${IfNot} ${Silent}
      ${IfNot} ${FileExists} "$WINDIR\Sysnative\msvcp140.dll"
      ${OrIfNot} ${FileExists} "$WINDIR\Sysnative\vcruntime140_1.dll"
      ${OrIfNot} ${FileExists} "$WINDIR\Sysnative\vcruntime140.dll"
        MessageBox MB_YESNO|MB_ICONQUESTION "缺少推理引擎所需的 Microsoft Visual C++ 运行库。现在打开微软官方下载页吗？请选择 x64 版本，安装后再启动模型。" IDNO vc_done
        ExecShell "open" "https://learn.microsoft.com/zh-cn/cpp/windows/latest-supported-vc-redist"
        vc_done:
      ${EndIf}
    ${EndIf}
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    CreateShortcut "$SMPROGRAMS\LowSpecLLM.lnk" "$INSTDIR\LowSpecLLM-Desktop.exe"
    CreateShortcut "$DESKTOP\LowSpecLLM.lnk" "$INSTDIR\LowSpecLLM-Desktop.exe"
    WriteRegStr HKCU "${KEY}" "DisplayName" "LowSpecLLM"
    WriteRegStr HKCU "${KEY}" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "${KEY}" "Publisher" "LowSpecLLM Contributors"
    WriteRegStr HKCU "${KEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${KEY}" "DisplayIcon" "$INSTDIR\LowSpecLLM-Desktop.exe"
    WriteRegStr HKCU "${KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegDWORD HKCU "${KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${KEY}" "NoRepair" 1
  ${EndIf}
SectionEnd

Section "Uninstall"
  SetShellVarContext current
  IfFileExists "$INSTDIR\.lowspecllm-install" +2
    Abort
  ReadRegStr $0 HKCU "${KEY}" "InstallLocation"
  ${If} $0 == "$INSTDIR"
    Delete "$SMPROGRAMS\LowSpecLLM.lnk"
    Delete "$DESKTOP\LowSpecLLM.lnk"
    DeleteRegKey HKCU "${KEY}"
  ${EndIf}
  !include "${REMOVE_LIST}"
  Delete "$INSTDIR\Uninstall.exe"
  ; Keep the marker to allow reinstallation alongside previously downloaded models.
SectionEnd
