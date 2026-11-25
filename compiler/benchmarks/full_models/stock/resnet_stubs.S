.section .text.error_stubs,"ax",@progbits
.option norelax
.balign 2
.globl printf
.type printf,@function
printf:
  li t0, 2147492988
  jr t0
.size printf, .-printf
.balign 2
.globl exit
.type exit,@function
exit:
  li t0, 2147492806
  jr t0
.size exit, .-exit
.section .note.GNU-stack,"",@progbits
