OUTPUT_ARCH(riscv)
ENTRY(provider_dense)
PHDRS { provider PT_LOAD FLAGS(5); }
SECTIONS {
 . = 0x100000000;
 .text : ALIGN(16) {
   KEEP(*(.text.provider_entry.dense))
   KEEP(*(.text.provider_entry.generic))
   *(.text .text.*)
 } :provider
 .rodata : ALIGN(16) { *(.rodata .rodata.* .srodata .srodata.*) } :provider
 .data : ALIGN(16) { *(.data .data.* .sdata .sdata.*) } :provider
 .bss : ALIGN(16) { *(.bss .bss.* .sbss .sbss.*) *(COMMON) } :provider
 /DISCARD/ : { *(.comment) *(.eh_frame*) }
}
