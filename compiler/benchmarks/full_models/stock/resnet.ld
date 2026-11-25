OUTPUT_ARCH(riscv)
ENTRY(provider_fx_conv_1)
PHDRS { payload PT_LOAD FLAGS(7); }
SECTIONS {
 . = 0x100000000;
 .text : { KEEP(*(.text.provider_*)) *(.text .text.*) } :payload
 .rodata : ALIGN(16) { *(.rodata .rodata.* .srodata .srodata.*) } :payload
 .data : ALIGN(16) { *(.data .data.* .sdata .sdata.*) } :payload
 .bss : ALIGN(16) { *(.bss .bss.* .sbss .sbss.* COMMON) } :payload
 /DISCARD/ : { *(.comment .note.GNU-stack .eh_frame .eh_frame_hdr) }
}
