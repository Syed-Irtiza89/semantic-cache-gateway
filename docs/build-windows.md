# Semantic Cache — local run helpers (Developer PowerShell / vcvars)

## Build engine
```
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd engine
set PATH=%USERPROFILE%\.cargo\bin;..\tools\protoc\bin;%PATH%
set PROTOC=%CD%\..\tools\protoc\bin\protoc.exe
cargo build --release
```

## ONNX
```
python ..\scripts\export_minilm_onnx.py
set SEMANTIC_ONNX_MODEL=%CD%\..\models\minilm\model.onnx
cargo run --release --features onnx -- --listen 0.0.0.0:50051
```
