; ModuleID = '/Users/pierreneter/WD/workplace--pierreneter/oss/qcpa/experiments/28-llvm-phase-ordering-qubo/programs/gcd_lcm.c'
source_filename = "/Users/pierreneter/WD/workplace--pierreneter/oss/qcpa/experiments/28-llvm-phase-ordering-qubo/programs/gcd_lcm.c"
target datalayout = "e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-n32:64-S128-Fn32"
target triple = "arm64-apple-macosx27.0.0"

; Function Attrs: noinline nounwind ssp uwtable(sync)
define i64 @lcm_sum(ptr noundef %0, i32 noundef %1, i64 noundef %2) #0 {
  %4 = alloca ptr, align 8
  %5 = alloca i32, align 4
  %6 = alloca i64, align 8
  %7 = alloca i64, align 8
  %8 = alloca i32, align 4
  %9 = alloca i64, align 8
  %10 = alloca i64, align 8
  %11 = alloca i64, align 8
  %12 = alloca i64, align 8
  store ptr %0, ptr %4, align 8
  store i32 %1, ptr %5, align 4
  store i64 %2, ptr %6, align 8
  store i64 0, ptr %7, align 8
  store i32 0, ptr %8, align 4
  br label %13

13:                                               ; preds = %61, %3
  %14 = load i32, ptr %8, align 4
  %15 = load i32, ptr %5, align 4
  %16 = icmp slt i32 %14, %15
  br i1 %16, label %17, label %64

17:                                               ; preds = %13
  %18 = load ptr, ptr %4, align 8
  %19 = load i32, ptr %8, align 4
  %20 = sext i32 %19 to i64
  %21 = getelementptr inbounds i64, ptr %18, i64 %20
  %22 = load i64, ptr %21, align 8
  store i64 %22, ptr %9, align 8
  %23 = load i64, ptr %6, align 8
  store i64 %23, ptr %10, align 8
  %24 = load i64, ptr %6, align 8
  %25 = load i64, ptr %6, align 8
  %26 = add nsw i64 %25, 1
  %27 = sub nsw i64 %26, 1
  %28 = sdiv i64 %24, %27
  store i64 %28, ptr %11, align 8
  br label %29

29:                                               ; preds = %32, %17
  %30 = load i64, ptr %10, align 8
  %31 = icmp ne i64 %30, 0
  br i1 %31, label %32, label %38

32:                                               ; preds = %29
  %33 = load i64, ptr %9, align 8
  %34 = load i64, ptr %10, align 8
  %35 = srem i64 %33, %34
  store i64 %35, ptr %12, align 8
  %36 = load i64, ptr %10, align 8
  store i64 %36, ptr %9, align 8
  %37 = load i64, ptr %12, align 8
  store i64 %37, ptr %10, align 8
  br label %29, !llvm.loop !5

38:                                               ; preds = %29
  %39 = load ptr, ptr %4, align 8
  %40 = load i32, ptr %8, align 4
  %41 = sext i32 %40 to i64
  %42 = getelementptr inbounds i64, ptr %39, i64 %41
  %43 = load i64, ptr %42, align 8
  %44 = load i64, ptr %9, align 8
  %45 = sdiv i64 %43, %44
  %46 = load i64, ptr %6, align 8
  %47 = mul nsw i64 %45, %46
  %48 = load i64, ptr %11, align 8
  %49 = load i64, ptr %11, align 8
  %50 = sub nsw i64 %48, %49
  %51 = add nsw i64 %47, %50
  %52 = load i64, ptr %7, align 8
  %53 = add nsw i64 %52, %51
  store i64 %53, ptr %7, align 8
  %54 = load i64, ptr %6, align 8
  %55 = icmp slt i64 %54, 0
  br i1 %55, label %56, label %60

56:                                               ; preds = %38
  %57 = load i64, ptr %6, align 8
  %58 = icmp sgt i64 %57, 0
  br i1 %58, label %59, label %60

59:                                               ; preds = %56
  store i64 0, ptr %7, align 8
  br label %60

60:                                               ; preds = %59, %56, %38
  br label %61

61:                                               ; preds = %60
  %62 = load i32, ptr %8, align 4
  %63 = add nsw i32 %62, 1
  store i32 %63, ptr %8, align 4
  br label %13, !llvm.loop !7

64:                                               ; preds = %13
  %65 = load i64, ptr %7, align 8
  ret i64 %65
}

attributes #0 = { noinline nounwind ssp uwtable(sync) "frame-pointer"="non-leaf-no-reserve" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="apple-m1" "target-features"="+aes,+altnzcv,+ccdp,+ccidx,+ccpp,+complxnum,+crc,+dit,+dotprod,+flagm,+fp-armv8,+fp16fml,+fptoint,+fullfp16,+jsconv,+lse,+neon,+pauth,+perfmon,+predres,+ras,+rcpc,+rdm,+sb,+sha2,+sha3,+specrestrict,+ssbs,+v8.1a,+v8.2a,+v8.3a,+v8.4a,+v8a" "tune-cpu"="apple-m5" }

!llvm.module.flags = !{!0, !1, !2, !3}
!llvm.ident = !{!4}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 0]}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"uwtable", i32 1}
!3 = !{i32 7, !"frame-pointer", i32 4}
!4 = !{!"Homebrew clang version 23.1.1"}
!5 = distinct !{!5, !6}
!6 = !{!"llvm.loop.mustprogress"}
!7 = distinct !{!7, !6}
