g++ -std=c++17 -O2 -D__HIP_PLATFORM_AMD__ -I. -I/opt/rocm-6.4.1/include probe6.cpp -L/opt/rocm-6.4.1/lib -Wl,-rpath,/opt/rocm-6.4.1/lib -lamdhip64 -o probe6
